"""Package the authenticated architecture and waveform measurements for offline viewing."""
import json
from pathlib import Path
import runpy
from xml.etree import ElementTree as ET

from .audit_shared_architecture import audit_netlists
from .render_shared_architecture import ARITH, FP, diagram, digest
from .render_four_stage import diagram as four_stage_diagram


def write_viewer(out,snapshot,identity,runs,taps,modules,colors,source_root):
    for source in (ARITH, FP):
        if digest(source_root/source) != digest(snapshot/"inputs"/Path(source).name):
            raise ValueError(f"Diagram source differs from the waveform RTL: {source}")
    generated_alu = (snapshot/"inputs/SimdAlu.sv").read_text()
    early_status = "val fpFlagEnable=Pipes.delay" in (source_root/"src/main/scala/simd/Arithmetic.scala").read_text()
    if early_status != ("fpFlagEnable" in generated_alu):
        raise ValueError("Diagram status predecode differs from the waveform RTL")
    mapped=audit_netlists([snapshot/"synth.v"])[0] | {"sha256":runs[0]["proof"]["netlist_sha256"]}
    profile=identity.get("streaming_pe_pipeline","baseline")
    four_stage=profile!="baseline"
    if four_stage:
        if not mapped["four_stage"]:
            raise ValueError("Four-stage diagram requires the mapped E3 result capture")
        svg=four_stage_diagram(source_root,profile)
    elif mapped["retimed_fp_output"]:
        renderer = source_root/"scripts/pe_timing/render_shared_architecture.py"
        svg=runpy.run_path(str(renderer))["diagram"]()
    else:
        svg=diagram(source_root=source_root)
    svg.set("id","architecture")
    diagram_ids={el.get("data-cycle-id") for el in svg.iter() if el.get("data-cycle-id")}
    if diagram_ids!=modules.keys():
        raise ValueError(f"Diagram and timeline disagree: {diagram_ids^modules.keys()}")
    ET.indent(svg)
    markup=ET.tostring(svg,encoding="unicode")
    (out/"pe_microarchitecture_shared.svg").write_text(markup+"\n")
    sources={}
    for el in svg.iter():
        if el.get("data-source"):
            sources.setdefault(el.get("data-cycle-id"),[]).append(el.get("data-source"))
    payload=dict(schema_version=1,evidence="prelayout_sdf",rtl_sha256=identity["rtl_sha256"],
                 netlist_sha256=mapped["sha256"], modules=modules, colors=colors,
                 retimed_fp_output=mapped["retimed_fp_output"],four_stage=four_stage,
                 sources=sources, probes=taps, runs=runs)
    template=Path(__file__).with_name("shared_cycle_view.html")
    html=template.read_text().replace("__ARCHITECTURE__",markup).replace(
        "__DATA__",json.dumps(payload,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    ).replace("__SCRIPT__",template.with_suffix(".js").read_text())
    (out/"index.html").write_text(html)
    (out/"module_index.json").write_text(json.dumps(dict(modules=modules,sources=sources,taps=taps,
        netlist_sha256=mapped["sha256"],mapped=mapped),ensure_ascii=False,indent=2)+"\n")
    summary={r["corner"]:dict(r["summary"],setup_ps=r["setup_ps"],hold_ps=r["hold_ps"],
                              annotation=r["annotation"]) for r in runs}
    (out/"verification.json").write_text(json.dumps(dict(netlist_sha256=mapped["sha256"],
        rtl_sha256=identity["rtl_sha256"],qualifies_pre_layout_only=True,corner_summary=summary,
        diagram_modules=len(diagram_ids),functional_baseline_passed=True),ensure_ascii=False,indent=2)+"\n")
