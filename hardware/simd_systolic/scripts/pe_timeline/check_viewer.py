#!/usr/bin/env python3
"""Exercise the exported HTML in Firefox, then save both default SVGs."""
import argparse
import base64
import json
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, ProxyHandler, build_opener
from xml.etree import ElementTree


def check(out, driver, firefox=None):
    opener = build_opener(ProxyHandler({}))

    def call(path, payload=None, method=None):
        body = None if payload is None else json.dumps(payload).encode()
        request = Request(driver.rstrip('/') + path, body, {'Content-Type': 'application/json'}, method=method)
        try:
            with opener.open(request, timeout=120) as response:
                return json.load(response)['value']
        except HTTPError as error:
            raise RuntimeError(error.read().decode()) from error

    options = {'args': ['-headless']}
    if firefox:
        options['binary'] = firefox
    session = call('/session', {'capabilities': {'alwaysMatch': {'browserName': 'firefox', 'moz:firefoxOptions': options}}})
    prefix = '/session/' + session['sessionId']

    def execute(script, args=(), async_=False):
        # Marionette injects into a separate realm. Evaluate in the page realm
        # so tests and the SVG exporter see the same projection as the UI.
        wrapper = 'return (window.wrappedJSObject || window).eval(' + json.dumps('(function(){' + script + '\n})') + ').apply(null, arguments);'
        return call(prefix + '/execute/' + ('async' if async_ else 'sync'), {'script': wrapper, 'args': list(args)})

    def ensure(script, args=()):
        result = execute(script, args)
        if result is not True:
            raise AssertionError(f'{result!r}: {script}')

    def load(run):
        result = execute('''
            const [run,done]=arguments;
            $('run').value=run; $('run').dispatchEvent(new Event('change'));
            const timeout=Date.now()+10000;
            const check=()=>state.data?.run.id===run || Date.now()>timeout ? done(state.data?.run.id) : setTimeout(check,20);
            check();
        ''', (run,), async_=True)
        if result != run:
            raise AssertionError(f'failed to load {run}: {result}')

    try:
        call(prefix + '/window/rect', {'width': 1510, 'height': 1510})
        call(prefix + '/url', {'url': (out / 'index.html').resolve().as_uri()})
        for _ in range(80):
            if execute('return !!document.getElementById("pe-architecture");'):
                break
            time.sleep(.125)
        else:
            raise AssertionError(execute('return document.getElementById("error").textContent;'))
        ensure('return state.data.run.id === "same_i8" && state.cell === "0,0" && state.lane === 0;')
        for id, name in [('pe-architecture', 'pe_microarchitecture.svg'), ('pe-timeline', 'pe_cycle_gantt.svg')]:
            raw = execute('return new XMLSerializer().serializeToString(document.getElementById(arguments[0]));', (id,))
            ElementTree.fromstring(raw)
            (out / name).write_text(raw + '\n')
        view = execute('return project();')
        by_key = {row['key']: row['spans'] for row in view['rows']}
        mul_key, product_key = ('shared_mul','shared_s1') if 'shared_mul' in by_key else ('int_mul','int_product')
        mul, product = by_key[mul_key][0], by_key[product_key][0]
        if not (mul['duration_cycles'] is None and mul['start_cycle'] == mul['end_cycle'] and
                mul['evidence_kind'] == 'rtl_mapping' and
                product['duration_cycles'] == 1 and product['evidence_kind'] == 'waveform'):
            raise AssertionError('export confused stage attribution with measured residence')
        (out / 'default_view.json').write_text(json.dumps(view, ensure_ascii=False, indent=2) + '\n')
        (out / 'viewer_preview.png').write_bytes(base64.b64decode(call(prefix + '/screenshot')))
        ensure('''
            const byId = id => [...document.querySelectorAll(`#${id} [data-module-id]`)].map(n=>n.dataset.moduleId).sort();
            const a = byId('pe-architecture'), b = byId('pe-timeline');
            return a.length === new Set(a).size && JSON.stringify(a) === JSON.stringify(b);
        ''')
        ensure('''
            const key = state.data.modules.some(m=>m.key==='shared_mul') ? 'shared_mul' : 'int_mul';
            const node = document.querySelector(`#pe-architecture [data-module-key=${key}]`);
            node.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}));
            const row = document.querySelector(`#pe-timeline [data-module-key=${key}]`);
            return row.getAttribute('aria-pressed') === 'true' && row.querySelector('[data-kind=comb]') !== null;
        ''')
        ensure('''
            const bar = document.querySelector('#pe-timeline [data-module-key=writeback] [data-kind=commit]');
            bar.dispatchEvent(new MouseEvent('click',{bubbles:true}));
            return document.querySelector('#pe-architecture [data-module-key=writeback]').getAttribute('aria-pressed') === 'true';
        ''')
        ensure('''
            const key = state.data.modules.some(m=>m.key==='shared_mul') ? 'shared_mul' : 'int_mul';
            for (let r=0;r<8;r++) for (let c=0;c<8;c++) {
              const cell = `${r},${c}`;
              document.querySelector(`#mesh [data-pe="${cell}"]`).click();
              const tx=state.data.events.pe[cell][0];
              if (state.cell!==cell || tx.events.accept-state.data.events.waves[tx.wave].cycle!==r+c ||
                  !document.querySelector(`#pe-timeline [data-module-id="streaming/${cell}/0/${key}"]`)) return false;
            }
            return true;
        ''')
        for run in ('same_i4','same_i16','same_f8','same_f16','tile_i8','tile_i16','tile_f8','tile_f16'):
            load(run)
            ensure('return document.querySelectorAll("#mesh button:enabled").length === 64 && project().rows.some(row=>row.spans.length);')
        load('pe_i8_ops')
        ensure('''
            $('transaction').value='1'; $('transaction').dispatchEvent(new Event('change'));
            return project().rows.find(row=>['shared_mul','int_mul'].includes(row.key)).status==='bypassed' &&
              project().rows.find(row=>['shared_carry','int_add'].includes(row.key)).spans.some(span=>span.kind==='comb');
        ''')
        load('pe_i8_dependency')
        ensure('''
            $('transaction').value='1'; $('transaction').dispatchEvent(new Event('change'));
            return !!document.querySelector('#pe-timeline [data-module-key=admission] [data-kind=dependency]') &&
              $('summary').textContent.includes('4 cycle提出 → 提交');
        ''')
        load('pe_i8_backpressure')
        ensure('''
            $('lane').value='1'; $('lane').dispatchEvent(new Event('change'));
            return $('summary').textContent.includes('65 cycleRTL 接受 → 提交') &&
              project().rows.find(row=>['shared_mul','int_mul'].includes(row.key)).status==='masked' &&
              project().rows.some(row=>row.spans.some(span=>span.kind==='hold'||span.kind==='backpressure'));
        ''')
        load('pe_i8_reset')
        ensure('''
            return !!document.querySelector('#pe-timeline [data-module-key=writeback] [data-kind=cancel]') &&
              !document.querySelector('#pe-timeline [data-module-key=writeback] [data-kind=commit]');
        ''')
        ensure('''
            try { validate({...state.data,links:[{source:'missing',target:'output'}]}); }
            catch { return true; }
            return false;
        ''')
        imported = execute('''
            const [done]=arguments;
            const data={...state.data,run:{...state.data.run,id:'offline_import'}};
            const transfer=new DataTransfer();
            transfer.items.add(new File([JSON.stringify(data)],'run.json',{type:'application/json'}));
            $('import-run').files=transfer.files;
            $('import-run').dispatchEvent(new Event('change'));
            const timeout=Date.now()+10000;
            const check=()=>state.data.run.id==='offline_import' || Date.now()>timeout ?
              done(state.data.run.id==='offline_import' && $('run-json').hidden) : setTimeout(check,20);
            check();
        ''', async_=True)
        if not imported:
            raise AssertionError('could not import a valid scenario offline')
        report = dict(passed=True, browser=session['capabilities']['browserVersion'], default_int8=True,
                      module_rows_bijective=True, keyboard_and_bidirectional_selection=True, array_cells_checked=64,
                      precisions_checked=5, masked_bypassed_dependency_backpressure_reset=True,
                      invalid_module_links_rejected=True, offline_file_import=True, static_svg_well_formed=True,
                      mapped_vs_measured_export=True)
        (out / 'viewer_verification.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report))
    finally:
        call(prefix, method='DELETE')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--driver', default='http://127.0.0.1:4444')
    parser.add_argument('--firefox')
    options = parser.parse_args()
    check(options.out, options.driver, options.firefox)
