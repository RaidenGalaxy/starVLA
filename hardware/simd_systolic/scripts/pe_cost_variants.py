#!/usr/bin/env python3
"""Build isolated post-DC PE controls from the archived streaming designs."""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "physical"), str(ROOT / "python")]
from build import rtl_digest, verified_snapshot_paths
from vcs_backend import ports
from synopsys import (authenticate, digest, equivalent, local_manifest,
                      mapped_exports, q, run_synthesis)

ARCHIVE = ROOT / "artifacts/shared_arithmetic"
CURRENT = ARCHIVE / "pe_four_stage/four_stage_norm/physical"
SHARED_F2 = ARCHIVE / "int64_core_removal/candidate/physical"
ORIGINAL = ARCHIVE / "baseline/physical"
PE = "pe1_streaming"
VARIANTS = ("independent_f2_9", "int_only", "fp_only")


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one source anchor: {before!r}")
    return source.replace(before, after)


def isolated_source(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("src", "rtl", "configs", "vendor"):
        shutil.copytree(source / name, dest / name, dirs_exist_ok=True)
    (dest / "project").mkdir(exist_ok=True)
    for name in ("build.sbt", "project/build.properties", "project/plugins.sbt"):
        if (source / name).is_file():
            shutil.copy2(source / name, dest / name)
    deps = dest / ".deps"
    if not deps.exists():
        deps.symlink_to(ROOT / ".deps", target_is_directory=True)


def elaborate(source, out, pipeline=None):
    out.mkdir(parents=True, exist_ok=True)
    main = f"runMain simd.Generate gemm 2 2 2 {out} 1"
    if pipeline:
        main += f" standard {pipeline}"
    subprocess.run(["sbt", "-J-Xmx8G", "-batch", main], cwd=source, check=True)


def independent(source, out, inputs):
    path = source / "src/main/scala/simd/Arithmetic.scala"
    text = path.read_text()
    text = replace_once(text, "for((w,f)<-Formats.widths.take(5).zipWithIndex)",
                        "integerChoices(4):=0.U;conversionChoices(4):=0.U\n"
                        "  for((w,f)<-Formats.widths.take(4).zipWithIndex)")
    text = replace_once(text, "val d=Module(new ScalarFp(64,cfg.stages))\n"
                        "  val active64=io.in.bits.fmt===10.U && io.in.bits.mask(0)",
                        "val d=Wire(new Bundle { val result=UInt(64.W); val flags=UInt(5.W) })")
    start = text.index("  d.io.clock:=clock;d.io.ce:=ce;", text.index("  val d=Wire"))
    end = text.index("  val laneFlags=", start)
    text = text[:start] + "  d.result:=0.U;d.flags:=0.U\n" + text[end:]
    text = text.replace("d.io.result", "d.result").replace("d.io.flags", "d.flags")
    text = replace_once(text,
        "Mux(isFmt(10),Mux(q.mask(0),d.result,q.acc(63,0)).pad(512),trimmed))",
        "trimmed)")
    text = replace_once(text, "Mux(isFmt(10),Mux(q.mask(0),d.flags,0.U),laneFlags))",
                        "laneFlags)")
    path.write_text(text)
    elaborate(source, out)
    alu = (out / "SimdAlu.sv").read_text()
    # The original streaming wrapper discarded illegal; the common F2 shell
    # uses it to prevent a state write. Decode the retired request's format.
    alu = replace_once(alu, "  output [3:0]   io_out_bits_ctx",
                       "  output         io_out_bits_illegal,\n  output [3:0]   io_out_bits_ctx")
    alu = replace_once(alu, "  assign io_out_bits_ctx = q_ctx;",
                       "  assign io_out_bits_illegal = q_fmt == 4 || q_fmt >= 10;\n"
                       "  assign io_out_bits_ctx = q_ctx;")
    (inputs / "SimdAlu.sv").write_text(alu)
    for name in ("SimdFpF2.sv", "SimdFpF2Core.sv"):
        shutil.copy2(source / "rtl" / name, inputs / name)


def one_family(source, out, inputs, variant):
    path = source / "src/main/scala/simd/SharedF2.scala"
    text = path.read_text()
    active = "false.B" if variant == "int_only" else "true.B"
    text = replace_once(text, "val fpActive=fpFormats.map(active).reduce(_||_)",
                        "val fpActive=" + active)
    # The FP-only selector is always FP even for masked lanes. Those lanes
    # keep the old C via the existing result mask.
    result = "(intData,intOverflow,0.U(5.W))" if variant == "int_only" else "(fpData,0.U(16.W),fpFlags)"
    text = replace_once(text, "(Mux(Formats.isInteger(q.fmt),intData,fpData),intOverflow,fpFlags)", result)
    path.write_text(text)
    path = source / "src/main/scala/simd/Arithmetic.scala"
    text = path.read_text()
    supported = "Formats.isInteger(q.fmt)" if variant == "int_only" else "Formats.isFloating(q.fmt)"
    text = replace_once(text, "val unsupported= !Formats.computeValid(q.fmt)", "val unsupported= !" + supported)
    path.write_text(text)
    if variant == "int_only":
        path = source / "rtl/SharedArithmetic.sv"
        text = path.read_text()
        text = replace_once(text, "fp_subtract_q <= fp_subtract;", "fp_subtract_q <= 1'b0;")
        text = replace_once(text, "if (k < LEAD_BLOCKS) begin : lead", "if (1'b0) begin : lead")
        # Disable the entire FP lead-output cone within the preserved DC
        # hierarchy. Its ports still exist to retain the shared ALU shape.
        start = text.index("  assign lzc_zeroes = ~|nonzero;")
        text = text[:start] + "  assign leading_zero_count = '0;\n  assign lzc_zeroes = 1'b1;\nendmodule\n"
        path.write_text(text)
        shutil.copy2(path, inputs / path.name)
    elaborate(source, out, "four_stage_norm")
    template = inputs / "SimdPE.sv"
    original = ports(template, "SimdPE")
    pe = out / "SimdPE.sv"
    special = ports(pe, "SimdPE")
    missing = {(d, n, w) for d, n, w in original if (d, n, w) not in special}
    expected = ("output", "io_out_bits_flags", 5) if variant == "int_only" else (
        "output", "io_out_bits_overflow", 16)
    if missing != {expected} or set(special) - set(original):
        raise ValueError(f"Unexpected interface specialization: {missing}")
    # CIRCT drops the disabled family's constant status pin in the embedded
    # PE. Retain its pin and output load in the synthesis comparison.
    _, disabled, width = expected
    text = pe.read_text()
    text, count = re.subn(r"(?m)^(  input\s+\[3:0\]\s+io_readCtx,)$",
                          rf"  output [{width-1}:0]  {disabled},\n\1", text)
    if count != 1:
        raise ValueError("Cannot restore the constant status pin")
    text = replace_once(text, "endmodule", f"  assign {disabled} = '0;\nendmodule")
    template.write_text(text)
    if set(ports(template, "SimdPE")) != set(original):
        raise ValueError("Top-level PE ports differ from the dual-family control")
    shutil.copy2(out / "SimdAlu.sv", inputs / "SimdAlu.sv")


def run(variant, results, jobs, phase):
    manifest = local_manifest()
    refs = json.loads((CURRENT / "libraries/libraries.json").read_text())
    root = results / variant
    out = root / PE / "synth"
    formal = out.parent / "formal"
    base = (SHARED_F2 if variant == "independent_f2_9" else CURRENT) / PE / "synth"
    original = json.loads((base / "build_identity.json").read_text())
    if phase == "prepare":
        verified_snapshot_paths(base, original)
        if out.exists():
            raise FileExistsError(f"Prepared input already exists: {out}")
        inputs = out / "inputs"
        shutil.copytree(base / "inputs", inputs)
        source = root / "source"
        release = "baseline" if variant == "independent_f2_9" else "pe_four_stage"
        isolated_source(ARCHIVE / release / "sources", source)
        if variant == "independent_f2_9":
            independent(source, root / "elaborated", inputs)
        else:
            one_family(source, root / "elaborated", inputs, variant)
        original.update(
            source_files={str(p.relative_to(out)): digest(p) for p in inputs.rglob("*") if p.is_file()},
            rtl_sha256=rtl_digest([*inputs.glob("*.sv"), *inputs.glob("*.v")], inputs / "common_cells"),
            formats=[name for name in original["formats"]
                     if variant == "independent_f2_9" or name.startswith("I" if variant == "int_only" else "F")
                     or (variant == "fp_only" and name == "BF16")],
            cost_variant=variant,
        )
        for key in ("mapped_outputs", "native_macro_instances", "native_macro_counts"):
            original.pop(key, None)
        (out / "build_identity.json").write_text(json.dumps(original, indent=2) + "\n")
    elif phase == "synth":
        identity = json.loads((out / "build_identity.json").read_text())
        verified_snapshot_paths(out, identity)
        inputs = out / "inputs"
        lib = authenticate(manifest["standard_cells"]["corners"]["tt25"]["db"])
        sram = Path(refs["sram_db"]["tt25"])
        files = [inputs / "fpnew_pkg.sv", *sorted(p for p in inputs.glob("*.sv") if p.name != "fpnew_pkg.sv")]
        body = f"""
set_host_options -max_cores {jobs}
set_app_var search_path [concat $search_path [list {q(inputs)} {q(inputs / 'common_cells')}]]
set_app_var target_library [list {q(lib)}]
set_app_var link_library [concat [list *] $target_library [list {q(sram)}]]
set_app_var verilogout_no_tri true
set_app_var compile_enable_constant_propagation_with_no_boundary_opt false
set_svf {q(out / 'design.svf')}
define_design_lib WORK -path {q(out / 'work')}
analyze -format sverilog -define SYNTHESIS [list {' '.join(q(p) for p in files)}]
elaborate SimdPE
current_design SimdPE
if {{![link]}} {{error "RTL link failed"}}
uniquify
set hierarchy [get_cells -hierarchical -filter {{is_hierarchical == true}}]
if {{[sizeof_collection $hierarchy] > 0}} {{set_ungroup $hierarchy false}}
source {q(ROOT / 'physical/tsmc7_constraints.tcl')}
simd_constrain 0
redirect -file {q(out / 'check_pre.rpt')} {{check_design}}
compile_ultra -no_autoungroup -no_boundary_optimization
{mapped_exports(out, 'pe', manifest['sram']['native'])}
"""
        run_synthesis(manifest, refs, out, identity, body)
    else:
        equivalent(manifest, refs, formal, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("phase", choices=("prepare", "synth", "equiv"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    run(args.variant, args.out.resolve(), args.jobs, args.phase)
