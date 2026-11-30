#!/usr/bin/env python3
"""read-pgmm.py LOG [--json OUT] (nested lane, 2026-12-01): PostgreSQL's mmgr-repros on the trap route, from a console
log of make-corpus-ovl.py's stages pg-malloc-ctl, pg-malloc, pg-pools-ctl and pg-pools (built by build-pg-mmgr.sh).
The observation and the verdict are trap/eval's own (b5b2/wt-trap): mmgr-repros/shared/run-defects.py's
observe_hosted(), dirs(), stem_of() and qualify_fault() (a faulting case is read with its own -control variant, as
the runner does), and tools/verdicts.py's judge() with the arm's configuration from corpus.json
and tools/arms.json, the pc resolved from the very image that ran (llvm-c9's llvm-nm). Only the transport differs: rc
from @@CASE-END (>= 128 read as a signal), a timeout from @@CASE-TIMEOUT (read as the runner's "[runner] TIMEOUT").
Prints the controls, one line per case and the tally per
arm and kind; --json writes the rows. Exit 2 when the log lacks a stage or a run; 0 otherwise."""
import importlib.util, json, re, sys
from pathlib import Path
W = Path('<hdd>/capstone/nested/b5b2/wt-trap')
C = Path('<hdd>/capstone/nested/b5b2/corpus')
CORPUS = W / 'capstone/bug-corpora/postgres/mmgr-repros'
sys.path.insert(0, str(W / 'capstone/ports/common/host'))
sys.path.insert(0, str(W / 'capstone/bug-corpora/tools'))
spec = importlib.util.spec_from_file_location('rd', CORPUS / 'shared/run-defects.py')
rd = importlib.util.module_from_spec(spec); spec.loader.exec_module(rd)
v = rd.v
LLVM = Path('<hdd>/capstone/llvm-c9/bin')
ARMS = {'malloc': 'virtual-malloc', 'pools': 'virtual-pg-pools'}


FOREIGN = (re.compile(r'\[\s*\d+\.\d+\][^\n]*\n?'), re.compile(r'TRAPTEST: tick [0-9.]+\n?'))  # read-ticklog.py's rules


def clean(t):
    """cut every console splice (a kernel line, init's ticker) out of the whole capture, whole or mid-line"""
    for p in FOREIGN:
        t = p.sub('', t)
    return t


def runs(t, label):
    out = {}
    for m in re.finditer(r'^@@CASE-BEGIN %s (\S+)$' % re.escape(label), t, re.M):
        stem = m.group(1)
        e = re.compile(r'^@@CASE-END %s %s rc=(\d+)$' % (re.escape(label), re.escape(stem)), re.M).search(t, m.end())
        out[stem] = None if not e else (t[m.end():e.start()], int(e.group(1)))
    return out


def result_of(text, rc):
    if '@@CASE-TIMEOUT' in text:
        text = text + '\n[runner] TIMEOUT\n'
    return text, {'kind': 'signal' if rc >= 128 else 'exit', 'value': rc}


def main():
    a = sys.argv[1:]
    js = None
    if '--json' in a:
        i = a.index('--json'); js = Path(a[i + 1]); del a[i:i + 2]
    if len(a) != 1:
        sys.exit(__doc__)
    t = clean(open(a[0], errors='replace').read().replace('\r', ''))
    corpus = json.loads((CORPUS / 'corpus.json').read_text())
    allrows = []
    for arm, armname in ARMS.items():
        RC, RR = runs(t, f'pg-{arm}-ctl'), runs(t, f'pg-{arm}')
        if not RC or not RR:
            print(f'ERROR pg-{arm}: no stage in the log'); sys.exit(2)
        spec_ = v.load_arms()[corpus['arm_configurations'][armname]]
        controls = []
        for n, d in enumerate(rd.dirs(CORPUS / 'controls')):
            stem = rd.stem_of(d); name = d.name.split('_', 2)[2].replace('_', '-')
            r = RC.get(stem)
            if r is None:
                print(f'ERROR pg-{arm}-ctl: no run of {stem}'); sys.exit(2)
            text, res = result_of(*r)
            o = rd.observe_hosted(n, text, res, v.Symbols(LLVM, C / f'pgmm/stage-{arm}-ctl/{stem}.dom'), set())
            seen = 'fault' if o.fault and o.attribution == 'probe' else ('complete' if o.completed else 'none')
            controls.append(v.Control(name, seen, f'fault in {o.fault.symbol}' if o.fault else o.notes))
            print(f'{arm} control {name:<14} {seen:<9} (expected {spec_["controls"].get(name)})')
        tally = {}
        for n, d in enumerate(rd.dirs(CORPUS)):
            stem = rd.stem_of(d); claims = json.loads((d / 'case.json').read_text())
            r = RR.get(stem)
            if r is None:
                print(f'ERROR pg-{arm}: no run of {stem}'); sys.exit(2)
            text, res = result_of(*r)
            img = C / f'pgmm/stage-{arm}-corpus/{stem}.dom'
            o = rd.observe_hosted(n, text, res, v.Symbols(LLVM, img), set(claims.get('fault_sites', [])))
            o.image_sha256 = v.sha256(img)
            if o.fault:
                cr = RR.get(stem + '-control')
                co = None
                if cr is not None:
                    ctext, cres = result_of(*cr)
                    co = rd.observe_hosted(n, ctext, cres, v.Symbols(LLVM, C / f'pgmm/stage-{arm}-corpus/{stem}-control.dom'), set())
                rd.qualify_fault(o, co)
            o.case, o.arm, o.controls = d.name, f'trap-{armname}', list(controls)
            verdict = v.judge(o, spec_)
            kind = 'temporal'   # mmgr-repros: five temporal cases (corpus.json)
            tally[(kind, verdict[0])] = tally.get((kind, verdict[0]), 0) + 1
            allrows.append(dict(arm=arm, case=d.name, kind=kind, verdict=verdict[0], reason=verdict[1],
                                detail=verdict[2], rc=r[1]))
            print(f'{arm:<6} {d.name[:46]:<46} {kind:<9} {verdict[0]}{":" + verdict[1] if verdict[1] else ""}  '
                  f'{verdict[2][:80]}')
        print(f'TALLY {arm} ' + ' '.join(f'{k}/{vv}={n}' for (k, vv), n in sorted(tally.items())))
    if js:
        js.write_text(json.dumps(allrows, indent=1))


main()
