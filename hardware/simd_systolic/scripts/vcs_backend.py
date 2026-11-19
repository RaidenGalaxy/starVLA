"""Run the existing C++ transaction drivers against a four-state VCS DUT.

Only the model access boundary is adapted. Parsers, RNG, DRAMSim3 and output
protocol remain the same C++ sources used by the Verilator reference backend.
"""
import hashlib
import json
import re
import subprocess
from pathlib import Path


def ports(path,top):
    raw=re.sub(r'/\*.*?\*/|//[^\n]*','',Path(path).read_text(),flags=re.S)
    match=re.search(r'\bmodule\s+'+re.escape(top)+r'\s*\((.*?)\);',raw,re.S)
    if not match:raise ValueError('missing flat generated top interface: '+top)
    result=[];direction=None;width=1
    for entry in match[1].split(','):
        entry=entry.strip()
        declaration=re.match(r'(input|output)\s+(?:wire\s+|logic\s+|reg\s+)?(?:\[(\d+):0\]\s*)?(\w+)\s*$',entry)
        if declaration:
            direction=declaration[1];width=int(declaration[2])+1 if declaration[2]else 1;name=declaration[3]
        elif direction and re.fullmatch(r'\w+',entry):name=entry
        else:raise ValueError('unsupported top port declaration: '+entry)
        result.append((direction,name,width))
    if len({name for _,name,_ in result})!=len(result):raise ValueError('duplicate top port')
    return result


CONTEXT=r'''#pragma once
#include <cstdint>
struct SimdVcsClock {
 static uint64_t& time(){static uint64_t t=0;return t;}
 static void setTimePs(uint64_t t){time()=t*1000;}
};
class VerilatedContext {
 public: void fatalOnError(bool){} bool gotError(){return false;}
 bool gotFinish(){return false;} void threads(unsigned){}
};
class Verilated {
 public: static void commandArgs(int,char**){}
 static VerilatedContext* threadContextp(){static VerilatedContext c;return &c;}
 static void traceEverOn(bool){}
};
'''


def generate(dest,top,top_file,main,dual_clock=False,settle_fs=1,sdf=None):
    fields=ports(top_file,top)
    ins=[(name,w)for direction,name,w in fields if direction=='input']
    outs=[(name,w)for direction,name,w in fields if direction=='output']
    ni=sum(w for _,w in ins);no=sum(w for _,w in outs)
    header=['#pragma once','#include "verilated.h"','#include "svdpi.h"',
            '#include <array>','#include <cstdint>',
            'extern "C" int simd_evaluate(unsigned long long,const svBitVecVal*,svBitVecVal*);',
            'class V'+top+' {','public:']
    for _,name,w in fields:
        typ='uint64_t'if w<=64 else f'std::array<uint32_t,{(w+31)//32}>'
        header.append(typ+' '+name+'{};')
    if top=='SramBankProbe':header.append('VSramBankProbe(){SimdVcsClock::time()=30000000;}')
    header+=['unsigned threads() const {return 1;}','void final(){}',
             'uint64_t last_clock=0;','void eval(){',
             f'svBitVecVal inputs[{(ni+31)//32}]={{}},outputs[{(no+31)//32}]={{}};']
    for group,bus in [(ins,'inputs'),(outs,'outputs')]:
        offset=0
        for name,w in group:
            for bit in range(w):
                expression=f'({name}>>{bit})'if w<=64 else f'({name}[{bit//32}]>>{bit%32})'
                if bus=='inputs':header.append(f'{bus}[{(offset+bit)//32}]|=(({expression}&1u)<<{(offset+bit)%32});')
            offset+=w
        if bus=='inputs':
            if not dual_clock:
                clocks=[name for name,_ in ins if name.lower().endswith('clock')]
                if len(clocks)!=1:raise ValueError('single-clock top must have exactly one clock')
                half_fs=1000000 if top=='SramBankProbe'else 500000
                header.append(f'if({clocks[0]}!=last_clock){{SimdVcsClock::time()+={half_fs};last_clock={clocks[0]};}}')
            header.append('simd_evaluate(SimdVcsClock::time(),inputs,outputs);')
    offset=0
    for name,w in outs:
        header.append(name+'={};')
        for bit in range(w):
            target=name if w<=64 else f'{name}[{bit//32}]'
            cast='uint64_t'if w<=64 else 'uint32_t'
            shift=bit if w<=64 else bit%32
            header.append(f'{target}|={cast}((outputs[{(offset+bit)//32}]>>{(offset+bit)%32})&1u)<<{shift};')
        offset+=w
    header+=['}','};']
    (dest/('V'+top+'.h')).write_text('\n'.join(header)+'\n')
    (dest/'verilated.h').write_text(CONTEXT)
    sv=['module SimdVcsBench;','timeunit 1fs; timeprecision 1fs;',
        'import "DPI-C" context task simd_driver_run();',
        'import "DPI-C" function int simd_driver_status();',
        'export "DPI-C" task simd_evaluate;']
    for direction,name,w in fields:
        initial=("='1"if name.lower().endswith('reset')else"='0")if direction=='input'else''
        sv.append(f'logic [{w-1}:0] {name}{initial};')
    sv.append(top+' dut ('+', '.join('.'+n+'('+n+')'for _,n,_ in fields)+');')
    if sdf:sv.append('initial $sdf_annotate('+json.dumps(str(sdf))+',dut,,,"MAXIMUM");')
    clocks=[name for name,_ in ins if name.lower().endswith('clock')]
    positions={};position=0
    for name,width in ins:positions[name]=position;position+=width
    changed=' || '.join(f'({name} !== packed_in[{positions[name]}])'for name in clocks)or"1'b0"
    sv+=['bit reset_seen=0;',f'task simd_evaluate(input longint unsigned target_fs,input bit [{ni-1}:0] packed_in,output bit [{no-1}:0] packed_out);',
         'bit clock_changed;',f'clock_changed={changed};',
         'if(target_fs>$time) #(target_fs-$time);']
    offset=0
    for name,w in ins:sv.append(f'{name}=packed_in[{offset}+:{w}];');offset+=w
    sv.append(f'if(clock_changed) #{settle_fs}; else #1;')
    resets=[name for name,_ in ins if name.lower().endswith('reset')]
    resetting=' || '.join(resets)or"1'b0"
    sv+=['if('+resetting+') reset_seen=1;',f'if(reset_seen && !({resetting})) begin']
    outnames={name for name,_ in outs}
    innames={name for name,_ in ins}
    for name,w in outs:
        if name.endswith('_ready'):
            valid=name[:-6]+'_valid'
            condition=valid if valid in innames else "1'b1"
        elif name=='readReady':condition='readEnable'if'readEnable'in innames else"1'b1"
        elif name=='writeReady':condition='writeValid'if'writeValid'in innames else"1'b1"
        elif name.endswith('_valid')or name in('io_busy','io_coreActive','io_memoryIdle','io_pending','readValid','writeDone','busy'):
            condition="1'b1"
        elif name=='readData'and'readValid'in outnames:
            # Native SRAM Q has clock-to-output delay even in unit-delay
            # mode. The bank BFM consumes at the following falling edge;
            # do not mistake the rising-edge transition for sampled data.
            condition='readValid && !clock'if top=='SramBankProbe'else'readValid'
        elif name in('io_readData','io_readFlags')and'io_readEnable'in innames:condition='io_readEnable'
        elif '_bits_'in name or name.endswith('_bits'):
            valid=name.split('_bits')[0]+'_valid'
            condition=valid if valid in outnames else "1'b0"
        else:continue
        sv.append(f'if(({condition}) && $isunknown({name})) $fatal(1,"Unknown valid output: {name}");')
    sv+=['end']
    offset=0
    for name,w in outs:sv.append(f'packed_out[{offset}+:{w}]={name};');offset+=w
    sv+=['endtask','initial begin simd_driver_run();',
         'if(simd_driver_status()!=0) $fatal(1,"C++ transaction driver failed");',
         '$display("SIMD_DRIVER_COMPLETE 0"); $finish; end','endmodule']
    (dest/'vcs_bench.sv').write_text('\n'.join(sv)+'\n')
    driver=main.read_text()
    # Renaming C++ main removes its implicit return-0 rule. Preserve that
    # language guarantee instead of letting a successful driver fall into UB.
    final_brace=driver.rfind('}')
    if final_brace<0:raise ValueError('missing transaction-driver entry point')
    driver=driver[:final_brace]+'\nreturn 0;\n'+driver[final_brace:]
    if dual_clock:
        if driver.count('now=t;')!=1:raise ValueError('ambiguous dual-clock time hook')
        driver=driver.replace('now=t;','now=t;SimdVcsClock::setTimePs(now);')
    (dest/'transaction_driver.cpp').write_text(driver)
    invocation='simd_transaction_main()'if re.search(r'int\s+main\s*\(\s*\)',driver)else'simd_transaction_main(strings.size(),args.data())'
    (dest/'vcs_driver.cpp').write_text(r'''
#define main simd_transaction_main
#include "transaction_driver.cpp"
#undef main
#include <iterator>
#include <fstream>
#include <iostream>
#include <exception>
#include <vector>
#include <string>
static int driver_status=1;
extern "C" int simd_driver_status(){return driver_status;}
extern "C" int simd_driver_run(){
 try {
  const char* path=std::getenv("SIMD_VCS_ARGV_FILE");
  if(!path)throw std::runtime_error("missing transaction-driver arguments");
  std::ifstream f(path,std::ios::binary);
  std::vector<std::string> strings;std::string arg;
  while(std::getline(f,arg,char(0)))strings.push_back(arg);
  if(strings.empty())throw std::runtime_error("empty transaction-driver arguments");
  std::vector<char*> args;for(auto& s:strings)args.push_back(s.data());args.push_back(nullptr);
  driver_status=simd_transaction_main(strings.size(),args.data());
 }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;driver_status=1;}
 std::cout.flush();std::cerr.flush();return 0;
}
'''.replace('simd_transaction_main(strings.size(),args.data())',invocation))
    return [dest/n for n in ['vcs_bench.sv','vcs_driver.cpp','transaction_driver.cpp','verilated.h','V'+top+'.h']]


def build(dest,top,inputs,bench,main,libraries=None,interface_file=None,gate_level=False,sdf=None,sample_delay_ps=100):
    bridge=bench/'vcs';bridge.mkdir(exist_ok=True)
    generated=generate(bridge,top,interface_file or next(p for p in inputs if p.name==top+'.sv'),main,
        top in('GemmSystem','TileSystem'),sample_delay_ps*1000 if sdf else 1,sdf)
    # C++ headers retain quoted relative includes beside the original driver.
    import shutil
    for p in bench.glob('*.hpp'):shutil.copy2(p,bridge/p.name)
    if (bench/'dramsim3.h').exists():shutil.copy2(bench/'dramsim3.h',bridge/'dramsim3.h')
    # X-2025.06-SP1's default optimization mis-evaluates dynamic F2
    # normalization (for example -6 * -6 after -6 * 0.5). Full access keeps
    # the event dependencies; both standalone reproduction and all-format
    # cross-simulator regression are retained as acceptance evidence.
    command=['vcs','-full64','-sverilog','-debug_access+all','-timescale=1ps/1fs','-top','SimdVcsBench',
             '+incdir+'+str(dest/'inputs'),'-CFLAGS','-std=c++17 -O2 -I'+str(bridge),
             '-o',str(dest/'simv'),*map(str,inputs),str(bridge/'vcs_bench.sv'),str(bridge/'vcs_driver.cpp')]
    if sdf:command+=['+neg_tchk','-negdelay','+sdfverbose']
    elif gate_level:command+=['+notimingcheck']
    elif any(p.name=='Tsmc7SramWrapper.sv'for p in inputs):command+=['+define+TSMC_CM_UNIT_DELAY','+notimingcheck']
    if libraries:command+=['-LDFLAGS',f'-L{libraries} -Wl,-rpath,{libraries} -ldramsim3']
    # The existing public launcher supplies the selected installation and license environment.
    command[0]='/opt/eda/bin/vcs'
    with(dest/'vcs-build.log').open('w')as log:
        subprocess.run(command,cwd=dest,stdout=log,stderr=subprocess.STDOUT,check=True)
    (dest/'sim').write_text('''#!/usr/bin/env python3
import os,re,subprocess,sys,tempfile
from pathlib import Path
root=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(prefix='simd-vcs-')as work:
    args=Path(work)/'argv'
    args.write_bytes(b'\\0'.join(os.fsencode(x)for x in sys.argv)+b'\\0')
    env={**os.environ,'SIMD_VCS_ARGV_FILE':str(args)}
    result=subprocess.run(['bash','-c','source /opt/synopsys/synopsys_env.sh; exec "$@"','simd-vcs',str(root/'simv')],cwd=os.getcwd(),env=env,capture_output=True,text=True)
    sys.stdout.write(result.stdout);sys.stderr.write(result.stderr)
    failed=result.returncode or result.stdout.count('SIMD_DRIVER_COMPLETE 0')!=1 or re.search(r'(?mi)^\s*(?:Error\b|Fatal\b|Assertion failed)|Timing violation|Warning-\[SDF',result.stdout+result.stderr)
    sys.exit(1 if failed else 0)
''')
    (dest/'sim').chmod(0o755)
    files=[*generated,dest/'simv',*list((dest/'simv.daidir').glob('*.so'))]
    (dest/'vcs-command.json').write_text(json.dumps(command,indent=2)+'\n')
    files.append(dest/'vcs-command.json')
    return {str(p.relative_to(dest)):hashlib.sha256(p.read_bytes()).hexdigest()for p in files}
