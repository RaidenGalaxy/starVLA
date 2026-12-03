#!/usr/bin/env python3
import argparse,json,random,subprocess,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'python'))
from runtime import validated_build,default_build
from simd_eval.reference import COMPUTE_FORMATS, Format,Op,WIDTHS,ACC_WIDTHS,operate,pack,to_bits

def make_vectors(count=100,exhaustive=False):
    r=random.Random(207);vs=[];expected=[]
    def add(fmt,op,a,b,c=0,mask=65535):
        tag=len(vs);vs.append(f'{int(fmt)} {int(op)} {a:x} {b:x} {c:x} {mask:x} {tag%16} {tag}\n')
        expected.append(operate(a,b,c,fmt,op,mask))
    for f in COMPUTE_FORMATS:
        w=WIDTHS[f];aw=ACC_WIDTHS[f];lanes=64//w
        ops=range(8 if f<Format.F4 else 4)
        edge=[0,1,(1<<w)-1,1<<(w-1),(1<<(w-1))-1]
        for op in ops:
            for a in edge:
                for b in edge:
                    add(f,op,pack([a]*lanes,w),pack([b]*lanes,w))
            for _ in range(count):
                add(f,op,r.getrandbits(64),r.getrandbits(64),r.getrandbits(aw*lanes),r.getrandbits(lanes))
        if f in (Format.I4,Format.F4) or (exhaustive and f==Format.F8):
            for a in range(1<<w):
                for b in range(1<<w): add(f,Op.MAC,a,b,mask=1)
    add(Format.F32,Op.MUL,0x800000,0x3f7fffff,mask=1)
    add(Format.F32,Op.MAC,0x80000001,0x3e800000,0x800000,mask=1)
    # Upper FP4/FP8-only lanes exercise the same precision rules at the
    # ends of the FP32 exponent range and through exact cancellation.
    for fmt in (Format.F4,Format.F8):
        width=WIDTHS[fmt];lane=64//width-1
        operands=(0,1,1<<(width-1),to_bits(1,fmt),to_bits(-1,fmt))
        addends=(0,1,0x80000000,0x80000001,0x7fffff,0x800000,
                 0x7f7fffff,0xff7fffff,0x7f800000,0x7f800001,0xbf800000)
        for a in operands:
            for b in operands:
                for acc in addends:
                    add(fmt,Op.MAC,a<<(lane*width),b<<(lane*width),acc<<(lane*32),1<<lane)
    return vs,expected


def validate_output(stdout,expected,stages=2,stall=False):
    """Reject corrupt, duplicate, unknown and early responses before certification."""
    seen=set()
    for line in stdout.splitlines():
        fields=line.split()
        if not fields:continue
        if not fields[0].lstrip('-').isdigit():
            if len(fields)==7 and fields[0].lower()in('x','z','?'):
                raise AssertionError('unknown ALU response tag: '+line)
            continue
        if len(fields)!=7:raise AssertionError('malformed ALU response: '+line)
        try:
            tag=int(fields[0]);data,flags,overflow=map(lambda x:int(x,16),fields[1:4])
            illegal,start,end=map(int,fields[4:])
        except ValueError as error:
            raise AssertionError('unknown or invalid ALU response: '+line)from error
        if not 0<=tag<len(expected):raise AssertionError('unexpected response tag: '+str(tag))
        if tag in seen:raise AssertionError('duplicate response tag: '+str(tag))
        seen.add(tag)
        actual=(data,flags,overflow)
        if actual!=expected[tag]or illegal!=0:
            raise AssertionError(f'vector {tag}: expected={expected[tag]} actual={actual}, illegal={illegal}')
        if start<0 or end-start<stages or(not stall and end-start!=stages):
            raise AssertionError(f'vector {tag}: invalid response latency {end-start}, expected {stages}')
    if seen!=set(range(len(expected))):raise AssertionError('missing outputs')


def check(stages=2,count=100,stall=False,exhaustive=False,build_dir=None,idle_gaps=False):
    vs,expected=make_vectors(count,exhaustive)
    dest=Path(build_dir).resolve()if build_dir else default_build('alu',stages);build_guard,caps=validated_build(dest)
    if caps['target']!='alu'or caps['stages']!=stages:raise ValueError('ALU build scope differs from requested check')
    vf=dest/'vectors.txt';vf.write_text(''.join(vs))
    command=[str(dest/'sim'),str(vf)]+(['101'] if stall else [])
    env={**os.environ,'SIMD_ALU_IDLE_GAPS':'1'}if idle_gaps else {k:v for k,v in os.environ.items()if k!='SIMD_ALU_IDLE_GAPS'}
    result=subprocess.run(command,capture_output=True,text=True,check=True,env=env)
    log=dest/('responses_idle.log'if idle_gaps else'responses_stall.log'if stall else'responses.log')
    log.write_text(result.stdout+result.stderr)
    validate_output(result.stdout,expected,stages,stall)
    report={'profile':'F2' if stages==2 else f'HF{stages}','vectors':len(vs),'random_seed':207,'backpressure':stall,'idle_gaps':idle_gaps,'passed':True,'rtl_sha256':caps['rtl_sha256'],'simulator_sha256':caps['simulator_sha256']}
    (dest/('verification_idle.json'if idle_gaps else'verification_stall.json' if stall else 'verification.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report));return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stages',type=int,default=2)
    p.add_argument('--count',type=int,default=100);p.add_argument('--stall',action='store_true')
    p.add_argument('--idle-gaps',action='store_true')
    p.add_argument('--exhaustive',action='store_true');p.add_argument('--build-dir',type=Path);a=p.parse_args()
    check(a.stages,a.count,a.stall,a.exhaustive,a.build_dir,a.idle_gaps)
