#!/usr/bin/env python3
"""Replay authenticated N7 SDF on the shared streaming PE and draw cycle views."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"physical"), str(ROOT/"python")]
from simd_eval.reference import Format
from simd_eval.technology import authenticate, digest, local_manifest
from pe_timing import sim, sta, shared_cycle_probes

IMPLEMENTATION = ROOT/"artifacts/shared_arithmetic/int64_core_removal"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot",type=Path,default=IMPLEMENTATION/"candidate/physical/pe1_streaming/synth")
    parser.add_argument("--array-inputs",type=Path,default=ROOT/".build/gemm_2_8x8_int64_removed_vcs/inputs")
    parser.add_argument("--sta",type=Path,default=IMPLEMENTATION/"candidate/prelayout/sta")
    parser.add_argument("--out",type=Path,default=IMPLEMENTATION/"pe_cycle")
    parser.add_argument("--source-root",type=Path,help="frozen diagram source for the specified PE")
    parser.add_argument("--jobs",type=int,default=3)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--render-only",action="store_true")
    mode.add_argument("--replay-only",action="store_true")
    args=parser.parse_args()
    snapshot, array_inputs, sta_out, out=(p.resolve() for p in (args.snapshot,args.array_inputs,args.sta,args.out))
    historical_snapshot=(IMPLEMENTATION/"candidate/physical/pe1_streaming/synth").resolve()
    default_source=IMPLEMENTATION/"candidate/sources" if snapshot==historical_snapshot else ROOT
    source_root=(args.source_root or default_source).resolve()
    identity=sta.qualify(snapshot,array_inputs)
    netlist=snapshot/"synth.v"
    net_hash=digest(netlist)
    manifest=local_manifest()
    descriptor=manifest["standard_cells"]["views"]["vlg"][manifest["profile"]["family"]+".v"]
    model=authenticate(descriptor)
    corners=json.loads((sta_out/"summary.json").read_text())
    selections=[("tt25","MAXIMUM"),(min(corners,key=lambda c:c["setup_ps"])["corner"],"MAXIMUM"),
                (min(corners,key=lambda c:c["hold_ps"])["corner"],"MINIMUM")]
    metadata=[]
    for name,column in dict(selections).items():
        corner=next(c for c in corners if c["corner"]==name)
        sdf=Path(corner["sdf"])
        paths=Path(corner["paths"])
        library=authenticate(manifest["standard_cells"]["corners"][name]["db"])
        if (corner["netlist_sha256"]!=net_hash or corner["sdf_sha256"]!=digest(sdf)
                or corner["constraints_sha256"]!=digest(snapshot/"design.sdc")
                or corner["paths_sha256"]!=digest(paths) or corner["library_sha256"]!=digest(library)):
            raise ValueError("Unmatched N7 timing artifact for "+name)
        metadata.append(dict(corner, delay_column=column))
    taps, registers=shared_cycle_probes.resolve(netlist)
    out.mkdir(parents=True,exist_ok=True)
    vectors,cases=sim.write_stimulus(out,[Format[f] for f in identity["formats"]],
                                    3 if registers.get("four_stage") else 2)
    if not args.render_only:
        def replay(corner):
            name=corner["corner"]
            build=out/"vcs"/name
            simulator=sim.build(build,netlist,model,taps,corner["sdf"],corner["delay_column"])
            def run(run_name, baseline):
                target=out/"waveforms"/run_name
                wave=sim.run(simulator,target,vectors,corner["period_ps"],baseline)
                (target/"identity.json").write_text(json.dumps(dict(netlist_sha256=net_hash,
                    sdf_sha256=None if baseline else corner["sdf_sha256"], model_sha256=descriptor["sha256"],
                    delay_column=corner["delay_column"], vectors_sha256=digest(vectors), wave_sha256=digest(wave),
                    tb_sha256=digest(build/"tb.sv"), simulator_sha256=digest(simulator),
                    log_sha256=digest(target/"run.log"),
                    annotation_sha256=None if baseline else digest(build/"annotation.log")),indent=2)+"\n")
                print("Completed VCS",run_name,flush=True)
            run(name,False)
            if name=="tt25":
                run("functional",True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(replay,metadata))
    if not args.replay_only:
        from pe_timing.shared_cycle_measure import package
        print(package(out,snapshot,identity,metadata,model,taps,registers,vectors,cases,source_root))


if __name__=="__main__":
    main()
