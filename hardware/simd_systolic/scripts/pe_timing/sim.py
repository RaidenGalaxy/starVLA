"""Generate deterministic streaming MAC stimulus and drive the native VCS model."""
from fractions import Fraction
from pathlib import Path
import subprocess

from simd_eval.reference import (Format, WIDTHS, ACC_WIDTHS, ENCODINGS, Op, operate, pack, to_bits)

from .probes import FORMATS


def stimulus(formats=FORMATS, commit_cycles=2):
    vectors, cases = [], []

    def cycle(reset=0, seed=0, seed_ctx=0, seed_data=0, valid=0,
              fmt=0, ctx=0, mask=0, a=0, b=0, read_ctx=0, clear=0):
        vectors.append((reset, seed, seed_ctx, seed_data, valid, fmt, ctx, mask, a, b, read_ctx, clear))
        return len(vectors)

    for fmt in formats:
        width = WIDTHS[fmt]
        lanes = 64 // width
        acc_width = ACC_WIDTHS[fmt]
        fp = fmt >= Format.F4
        dst = Format.F64 if fmt == Format.F64 else Format.F32
        a_values = (-3, 5, 3, -2) if not fp else (Fraction(3,2), -1, 3, 2)
        b_values = (5, 3, -3, 7) if not fp else (3, Fraction(3,2), 2, -3)
        with_mask = (1 << lanes)-1
        scenarios = [('single',[0]),('independent',[0,1,2,3]), ('dual',[0,1]), ('feedback',[0,0,0]),
                     ('masked',[0,0]),('arithmetic',[0]*5),('isolated',[0]),('reset',[0])]
        scenarios += [('dual_reference_t1',[0]),('dual_reference_t2',[1])]
        if commit_cycles == 3:
            scenarios += [('reset_e3',[0]),('reset_e4',[0])]
        if fp:
            scenarios.append(('special',[0]))
        for scenario, contexts in scenarios:
            for _ in range(4):
                cycle(reset=1)
            state = [0]*16
            sticky = [0]*16
            # Push FP32/FP64 results around the halfway point near 2^26/
            # 2^55 (ULP = 8), so rounding is exercised even for E2M1.
            if fp:
                base = 1 << (55 if dst == Format.F64 else 26)
                initial = [to_bits(base+(i%2)*8,dst) for i in range(lanes)]
                if scenario == 'special':
                    exp, frac = ENCODINGS[dst]
                    initial = [((1<<exp)-1)<<frac for _ in range(lanes)]
            else:
                initial = [i*41+1 for i in range(lanes)]
            for ctx in sorted(set(contexts)):
                state[ctx] = pack(initial,acc_width)
                cycle(seed=1,seed_ctx=ctx,seed_data=state[ctx])
                cycle()
            if fp:
                _, fraction = ENCODINGS[fmt]
                dense = to_bits(1,fmt) | ((1 << fraction)-1)
                directed = [(dense,dense), (1,dense), (1 << fraction,1), (dense,1), (0,dense)]
            else:
                limit = 1 << (width-1)
                directed = [(limit-1,limit-1), (-limit,-1), (-1,-1), (1,1), (0,1)]
            transactions = []
            for seq,ctx in enumerate(contexts):
                source_seq = 1 if scenario=='dual_reference_t2' else seq
                a = a_values[source_seq%4]
                b = [b_values[(source_seq+i)%4] for i in range(lanes)]
                a = to_bits(a,fmt) if fp else int(a) & ((1<<width)-1)
                b = pack([to_bits(x,fmt) if fp else x for x in b],width)
                if scenario in ('arithmetic','isolated'):
                    a, scalar_b = directed[seq]
                    a &= (1<<width)-1
                    b = pack([scalar_b]*lanes,width)
                mask = with_mask
                if scenario == 'masked':
                    mask &= (0x5555 if seq == 0 else 0xaaaa)
                accept = cycle(valid=1,fmt=int(fmt),ctx=ctx,mask=mask,a=a,b=b)
                new, flags, overflow = operate(pack([a]*lanes,width),b,state[ctx],fmt,Op.MAC,mask)
                sticky[ctx] |= flags
                transactions.append(dict(accept=accept, ctx=ctx, mask=mask, a=hex(a), b=hex(b),
                                         accumulator=hex(state[ctx]), result=hex(new),
                                         flags=flags, overflow=overflow, aborted=scenario.startswith('reset'),
                                         isolated=scenario in ('isolated','special') or scenario.startswith('dual_reference_'),
                                         special=scenario=='special',
                                         transaction_id=f'{fmt.name}/{scenario}/T{seq+1}',
                                         transaction_label=f'T{seq+1}', continuous_pair=scenario=='dual'))
                state[ctx] = new
                if scenario.startswith('reset'):
                    offset = {'reset':1,'reset_e3':2,'reset_e4':3}[scenario]
                    for _ in range(offset-1):
                        cycle(fmt=int(fmt),ctx=ctx,a=a,b=b,mask=mask)
                    cycle(reset=1,fmt=int(fmt),ctx=ctx,a=a,b=b,mask=mask)
                    state[ctx] = sticky[ctx] = 0
                if scenario in ('feedback','masked','arithmetic','isolated','special') or scenario.startswith('dual_reference_'):
                    for _ in range(3):
                        cycle(fmt=int(fmt),ctx=ctx,a=a,b=b,mask=mask)
            check_contexts = {}
            for ctx in sorted(set(contexts)):
                for _ in range(4):
                    cycle(fmt=int(fmt),ctx=contexts[-1],read_ctx=ctx)
                check_contexts[ctx] = dict(cycle=len(vectors), state=hex(state[ctx]), sticky=sticky[ctx])
            primary = min(check_contexts)
            cases.append(dict(format=fmt.name, scenario=scenario, transactions=transactions,
                              read_cycle=check_contexts[primary]['cycle'], state=hex(state[primary]),
                              sticky=sticky[primary], readback=check_contexts,
                              view_mode='dual' if scenario=='dual' else 'single',
                              evidence_only=scenario.startswith('dual_reference_')))
    return vectors, cases


def build(out, netlist, model, taps, sdf, column):
    out.mkdir(parents=True, exist_ok=True)
    inputs = [('clock',1),('reset',1),('io_in_valid',1),('io_in_bits_a',64),('io_in_bits_b',64),
              ('io_in_bits_fmt',4),('io_in_bits_mask',16),('io_in_bits_ctx',4),('io_in_bits_clear',1),
              ('io_readCtx',4),('io_seed_valid',1),('io_seed_bits_ctx',4),('io_seed_bits_data',512),
              ('io_seed_bits_flags',5)]
    outputs = [('io_out_valid',1),('io_out_bits_flags',5),('io_out_bits_overflow',16),
               ('io_readData',512),('io_readFlags',5),('io_pending',16)]
    declarations = '\n'.join(f'  {kind} [{n-1}:0] {name};'
                             for kind, ports in [('logic',inputs),('wire',outputs)] for name,n in ports)
    connections = ',\n    '.join(f'.{name}({name})' for name,_ in inputs+outputs)
    wires = '\n'.join(f'  wire [{tap["width"]-1}:0] w_{name} = '
                      f'{tap["scope"].removeprefix("tb.")}.{tap["expression"]};'
                      for name,tap in taps.items())
    source = f'''module tb;
  timeunit 1ps;
  timeprecision 1fs;
{declarations}
  SimdPE dut (
    {connections});
{wires}

  string vcd, vectors;
  logic [31:0] drive_index;
  integer fd, count, index, period;
  initial begin
    if (!$value$plusargs("vectors=%s", vectors) || !$value$plusargs("wave=%s", vcd) ||
        !$value$plusargs("period=%d", period) || period < 400)
      $fatal(1, "Missing simulation arguments");
    clock = 0;
    reset = 1;
    io_in_valid = 0;
    io_in_bits_a = 0;
    io_in_bits_b = 0;
    io_in_bits_fmt = 0;
    io_in_bits_mask = 0;
    io_in_bits_ctx = 0;
    io_in_bits_clear = 0;
    io_readCtx = 0;
    io_seed_valid = 0;
    io_seed_bits_ctx = 0;
    io_seed_bits_data = 0;
    io_seed_bits_flags = 0;
    drive_index = 0;
    $display("PE_BENCH_START");
    if (!$test$plusargs("baseline"))
      $sdf_annotate("{sdf}", dut, , "annotation.log", "{column}");
    $display("PE_BENCH_ANNOTATED");
    $dumpfile(vcd);
    $dumpvars(1, tb);
    if ($test$plusargs("power")) $dumpvars(0, dut);
    fd = $fopen(vectors, "r");
    if (!fd) $fatal(1, "Could not read vectors");
    index = 0;
    while (!$feof(fd)) begin
      #100;
      count = $fscanf(fd, "%d %d %d %h %d %d %d %h %h %h %d %d\\n",
        reset, io_seed_valid, io_seed_bits_ctx, io_seed_bits_data,
        io_in_valid, io_in_bits_fmt, io_in_bits_ctx, io_in_bits_mask, io_in_bits_a, io_in_bits_b,
        io_readCtx, io_in_bits_clear);
      if (count == 12) begin
        drive_index = index+1;
        #(period/2-100); clock = 0;
        #(period-period/2); clock = 1;
        index++;
      end else if (!$feof(fd)) $fatal(1, "Malformed vector");
    end
    $fclose(fd);
    $display("PE_TIMING_COMPLETE cycles=%0d", index);
    $finish;
  end
endmodule
'''
    tb = out / 'tb.sv'
    tb.write_text(source)
    command = ['/opt/eda/bin/vcs','-full64','-sverilog','-debug_access+all','-timescale=1ps/1fs',
               '+neg_tchk','-negdelay','-top','tb','-o',str(out/'simv'),str(model),str(netlist),str(tb)]
    with (out/'compile.log').open('w') as log:
        subprocess.run(command,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
    return out/'simv'


def run(simulator, directory, vectors, period_ps, baseline=False, power=False):
    directory.mkdir(parents=True,exist_ok=True)
    waveform = directory/'wave.vcd'
    args = [str(simulator), '-no_save', f'+wave={waveform}',
            f'+vectors={vectors}', f'+period={period_ps}']
    if baseline:
        args.append('+baseline')
    if power:
        args.append('+power')
    with (directory/'run.log').open('w') as log:
        subprocess.run(['bash','-c','source /opt/synopsys/synopsys_env.sh; exec "$@"',
                        'pe-sdf',*args],cwd=directory,stdout=log,stderr=subprocess.STDOUT,
                       check=True,timeout=600)
    if 'PE_TIMING_COMPLETE' not in (directory/'run.log').read_text() or not waveform.is_file():
        raise ValueError(f'Incomplete run: {directory}')
    return waveform


def write_stimulus(out, formats=FORMATS, commit_cycles=2):
    vectors,cases = stimulus(formats,commit_cycles)
    path = out/'vectors.txt'
    with path.open('w') as stream:
        for reset,seed,seed_ctx,seed_data,valid,fmt,ctx,mask,a,b,read_ctx,clear in vectors:
            stream.write(f'{reset} {seed} {seed_ctx} {seed_data:x} {valid} {fmt} {ctx} {mask:x} '
                         f'{a:x} {b:x} {read_ctx} {clear}\n')
    return path,cases
