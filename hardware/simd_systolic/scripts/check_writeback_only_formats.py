#!/usr/bin/env python3
"""Check that writeback-only formats are rejected at each compute entry."""
import argparse
import resource
import subprocess
from pathlib import Path

from runtime import validated_build
from simd_eval.architecture import CORE_PS, MEMORY_PS
from simd_eval.reference import Format


def check_format(build, out, caps, fmt):
    target = caps['target']
    if fmt.name in caps['formats'] or (fmt.name in caps['output_formats']) != (target == 'gemm'):
        raise AssertionError(f'{fmt.name} compute and output capabilities differ from the contract')
    code = int(fmt)
    out.mkdir(parents=True, exist_ok=True)
    trace = out/'vectors.txt'
    command = [str(build/'sim'), str(trace)]
    if target == 'alu':
        trace.write_text(f'{code} 1 ffff ffff ffff 1 3 0\n')
    elif target == 'pe':
        # The rejected instruction attempts to clear a seeded context.
        trace.write_text(f'{code} 1 ffff ffff 1 3 1 0 0 0 2a 5\n'
                         '0 1 1 1 1 3 0 1\n')
        command.append('--state-stress')
    elif target == 'array':
        payload = ' '.join(['1']*(caps['rows']+2*caps['cols']))
        trace.write_text(f'I {code} 0 1 0 1 {payload}\n')
    elif target == 'system':
        masks = ' '.join(['1']*caps['cols'])
        trace.write_text(f'C {code} 1 1 1 1 {masks} 17\n')
        command.extend([str(CORE_PS), str(MEMORY_PS), '-', str(out/'dram'), '207'])
    elif target == 'gemm':
        # Scratch contents are immaterial. Rejection precedes either DMA.
        trace.write_text(f'G {code} 1 1 1 0 64 128 8 8 8 17\n')
        command.extend([str(CORE_PS), str(MEMORY_PS), '-', str(out/'dram'), '207'])
    else:
        raise ValueError('expected an ALU, PE, array, system or GEMM build')
    assertion = {'array':'unsupported array compute format','system':'unsupported tile compute format'}.get(target)
    def no_core_dump():
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    simulation = subprocess.run(command, check=assertion is None, capture_output=True,
                                text=True, timeout=120, preexec_fn=no_core_dump)
    log = simulation.stdout+simulation.stderr
    (out/'simulation.log').write_text(log)
    if assertion:
        if simulation.returncode==0 or assertion not in log:
            raise AssertionError(f'{target} did not reject the unsupported format')
        print(f'{target}: {fmt.name} compute rejection passed')
        return
    lines = [line.split() for line in simulation.stdout.splitlines()]
    if target == 'alu':
        responses = [line for line in lines if len(line)==7 and line[0].isdigit()]
        assert len(responses)==1
        tag, data, flags, overflow, illegal, start, end = responses[0]
        assert (int(tag), int(data,16), int(flags,16), int(overflow,16), int(illegal))==(0,0,0,0,1)
        assert int(end)-int(start)==2
    elif target == 'pe':
        assert [line for line in lines if line[0]=='E']==[['E','0','3']]
        results = [(int(line[1]),int(line[2],16),int(line[3]),int(line[4]))
                   for line in lines if line[0]=='O']
        assert results==[(0,0,0,0),(1,43,0,0)]
        assert [int(line[3]) for line in lines if line[:2]==['P','3']]==[5]
    else:
        assert [line for line in lines if line[0]=='F']==[['F','17','1']]
        summary = next(line for line in lines if line[0]=='S')
        assert summary[4:7]==['0','0','0'] and all(line[0]!='W' for line in lines)
    print(f'{target}: {fmt.name} compute rejection passed')


def run(build, out):
    guard, caps = validated_build(build)
    for fmt in (Format.I64, Format.F64):
        check_format(build, out/fmt.name.lower(), caps, fmt)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--build-dir',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    run(args.build_dir.resolve(),args.out.resolve())
