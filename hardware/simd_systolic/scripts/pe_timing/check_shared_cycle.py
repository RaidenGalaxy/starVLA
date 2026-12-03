#!/usr/bin/env python3
"""Check the shared PE viewer in Firefox and print the single/dual figures."""
import argparse
from base64 import b64decode
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
from xml.etree import ElementTree as ET


def check(out, driver, firefox):
    opener=build_opener(ProxyHandler({}))
    def call(path,data=None,method=None):
        req=Request(driver.rstrip("/")+path,data=None if data is None else json.dumps(data).encode(),
                    headers={"Content-Type":"application/json"},method=method)
        try:
            with opener.open(req,timeout=90) as r:
                return json.load(r)["value"]
        except HTTPError as exc:
            raise RuntimeError(exc.read().decode(errors="replace")) from exc
    options={"args":["-headless"]}
    if firefox:
        options["binary"]=firefox
    capability=call("/session",{"capabilities":{"alwaysMatch":{"browserName":"firefox","moz:firefoxOptions":options}}})
    prefix="/session/"+capability["sessionId"]

    def execute(source):
        wrapped="return (window.wrappedJSObject||window).eval("+json.dumps("(function(){"+source+"\n})()")+");"
        return call(prefix+"/execute/sync",{"script":wrapped,"args":[]})

    def require(js):
        if execute(js) is not True:
            raise ValueError("Shared cycle viewer check failed:\n"+js)

    def vector_pdf(name):
        path=out/(name+".svg")
        content=path.read_text()
        root=ET.fromstring(content)
        _,_,w,h=map(float,root.get("viewBox").split())
        with TemporaryDirectory(prefix="print-",dir=out) as directory:
            page=Path(directory)/"page.html"
            page.write_text('<!doctype html><meta charset="utf-8"><style>'
                            f'@page{{size:{w+2}px {h+2}px;margin:0}}'
                            'html,body{margin:0}svg{display:block;margin:1px}</style>'+content)
            call(prefix+"/url",{"url":page.resolve().as_uri()})
            call(prefix+"/execute/async",{"script":"document.fonts.ready.then(()=>arguments[0](true));","args":[]})
            pdf=b64decode(call(prefix+"/print",{"page":{"width":(w+2)*2.54/96,"height":(h+2)*2.54/96},
                  "margin":dict(top=0,bottom=0,left=0,right=0),"scale":1,"background":True,"shrinkToFit":False}),validate=True)
        if not pdf.startswith(b"%PDF-"):
            raise ValueError("Firefox did not return a PDF")
        (out/(name+".pdf")).write_bytes(pdf)
        subprocess.run(["pdftoppm","-r","100","-singlefile","-png",str(out/(name+".pdf")),str(out/name)],
                       check=True,timeout=60)

    def select(corner,fmt,scenario):
        execute(f'''
$("corner").value={json.dumps(corner)}; $("format").value={json.dumps(fmt)}; update();
$("scenario").value={json.dumps(scenario)}; $("transaction").value="0"; selected=null; update();
''')

    names=[]
    try:
        call(prefix+"/window/rect",{"width":1660,"height":1400})
        call(prefix+"/url",{"url":(out/"index.html").as_uri()})
        require('return current().c.format==="I8" && current().c.scenario==="single";')
        pair_count=0
        for corner in execute('return data.runs.map(run=>run.corner);'):
            for fmt in ("I4","I8","I16","I32","F4","F8","F16","BF16","F32"):
                select(corner,fmt,"dual")
                require('''
const {run,c,tx}=current();
const expected=new Set([...$("architecture").querySelectorAll("[data-cycle-id]")]
  .map(el=>el.dataset.cycleId).filter(id=>active(id,c.format)));
const rows=[...$("timeline").querySelectorAll("[data-cycle-row]")];
if(rows.length!==expected.size||!rows.every(el=>expected.delete(el.dataset.cycleRow))) return false;
if(!c.pipeline.identity_checked || c.pipeline.commit_interval_cycles!==1) return false;
if(run.corner==="tt25" && (!c.state_match || !c.transactions.every(t=>t.numeric_match))) return false;
if(!$("status").textContent.includes("数值"+(tx.numeric_match?"通过":"失败")) ||
   !$("status").textContent.includes("读回"+(c.state_match?"通过":"失败"))) return false;
return rows.every(el=>{
  const points=[...el.querySelectorAll("[data-transaction-id]")];
  return points.length===2 && points.every((p,i)=>p.dataset.transactionId===c.transactions[i].transaction_id);
});
''')
                pair_count+=1

        select("tt25","I8","dual")
        require('''
const arch=$("architecture").querySelector('[data-cycle-id="product"]');
arch.dispatchEvent(new MouseEvent("click",{bubbles:true}));
let row=$("timeline").querySelector('[data-cycle-row="product"]');
if (row.getAttribute("aria-pressed")!=="true") return false;
$("timeline").querySelector('[data-cycle-row="accumulate"] [data-track="T2"]')
  .dispatchEvent(new KeyboardEvent("keydown",{key:"Enter",bubbles:true}));
return current().tx.ctx===1 &&
  $("architecture").querySelector('[data-cycle-id="accumulate"]').getAttribute("aria-pressed")==="true";
''')
        require('''
$("architecture").querySelector('[data-cycle-id="round"]').dispatchEvent(new MouseEvent("click",{bubbles:true}));
return current().c.format==="F16" &&
  $("timeline").querySelector('[data-cycle-row="round"]').getAttribute("aria-pressed")==="true";
''')
        select("tt25","I8","masked")
        require('$("transaction").value="1";update();return $("timeline").textContent.includes("lane 0 已屏蔽");')
        select("tt25","F16","reset")
        require('return current().tx.trace.commit_ps===null && $("timeline").textContent.includes("复位中断");')
        if execute('return data.four_stage === true;'):
            for scenario in ("reset_e3","reset_e4"):
                select("tt25","F16",scenario)
                require('return current().tx.trace.commit_ps===null && current().c.state_match;')
            select("tt25","F16","feedback")
            require('''
return current().tx.same_ctx_issue_cycles===4 && current().tx.commit_to_reuse_cycles===1 &&
  $("timeline").textContent.includes("写回→复用 1.000c") &&
  !$("stage-slack").hidden && $("stage-metrics").textContent.includes("E4→E5 反馈");
''')

        for fmt in ("I8","F16"):
            for scenario in ("single","dual"):
                select("tt25",fmt,scenario)
                overflow=execute('''
const svg=$("timeline"), vb=svg.viewBox.baseVal;
return [...svg.querySelectorAll("text")].flatMap(t=>{
  const b=t.getBBox();
  return b.x>=0 && b.y>=0 && b.x+b.width<=vb.width+1 && b.y+b.height<=vb.height+1 ? [] :
    [{label:t.textContent,x:b.x,y:b.y,width:b.width,height:b.height,figure:[vb.width,vb.height]}];
});
''')
                if overflow:
                    raise ValueError(f"Text outside the {fmt} {scenario} SVG: {overflow}")
                name="pe_cycle_alignment_"+("int8" if fmt=="I8" else "fp16")+("_dual" if scenario=="dual" else "")
                xml=execute('return new XMLSerializer().serializeToString($("timeline"));')
                ET.fromstring(xml)
                (out/(name+".svg")).write_text(xml+"\n")
                names.append(name)
        for name in ["pe_microarchitecture_shared",*names]:
            vector_pdf(name)
        return {"browser":capability["capabilities"]["browserVersion"],"dual_views_verified":pair_count,
                "bidirectional_highlighting":True,"reset_and_masked_verified":True,"exports":names}
    finally:
        call(prefix,method="DELETE")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=lambda s:Path(s).resolve())
    parser.add_argument("--driver",default="http://127.0.0.1:4447")
    parser.add_argument("--firefox")
    args=parser.parse_args()
    verification=check(args.out,args.driver,args.firefox)
    path=args.out/"verification.json"
    data=json.loads(path.read_text())
    data["viewer"]=verification
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(verification,ensure_ascii=False))
