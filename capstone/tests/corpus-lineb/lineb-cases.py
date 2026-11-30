#!/usr/bin/env python3
"""lineb-cases.py (nested lane, 2026-12-01): trap/eval's own one-boot corpus runner, tools/run-virtual-cases.py
(b5b2/wt-trap), carried onto B5b-2's trap route. Its plan (which images run with which argv, controls first), its
observations and its judge are imported and reused unchanged; only the transport differs (a make-corpus-ovl-style stage
run by /init, read back from the console between @@CASE-BEGIN and @@CASE-END lines).

  lineb-cases.py stage --corpus DIR --arm ARM --sdk SDK --label LABEL --out STAGEDIR
                       [--prebuilt B --prebuilt-controls C] [--cc-arg X ...] [--per SECONDS]
      Builds the plan exactly as run-virtual-cases.py does (non-hosted: each case's case.c + shared/driver.c at -O0
      -DCORPUS_VIRTUAL plus --cc-arg, and the arm's generic controls from postgres/c-repros/shared/controls.c; hosted
      (--prebuilt): the port's programs and its controls build, argv from HOSTED[corpus]). Writes STAGEDIR/stage/run.sh,
      img.tar.xz, capstone-vexec, and STAGEDIR/plan.json (the steps, each image's sha256, the build). Refuses an
      existing STAGEDIR.
  lineb-cases.py ovl OUT STAGEDIR...
      An overlay: trapk/fpga/boot5's /init and smoke.dom, an empty probes.list, and the stages in the order given.
  lineb-cases.py read LOG STAGEDIR... [--json OUT]
      Per stage, the runner's own controls/rows/judge loop on the runs read from LOG; prints each control, each row and
      the tally. Exit 2 if a stage or a step is absent from the log."""
import argparse, hashlib, importlib.util, io, json, re, shutil, subprocess, sys, tarfile
from pathlib import Path
W = Path('<hdd>/capstone/nested/b5b2/wt-trap')
spec_ = importlib.util.spec_from_file_location('rvc', W / 'capstone/bug-corpora/tools/run-virtual-cases.py')
R = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(R)
v = R.v
LLVM = Path('<hdd>/capstone/llvm-c9/bin')


class _Symbols(v.Symbols):
    """verdicts.Symbols with one change, the one deviation from the runner: a zero-size symbol (a label such as wmem's
    wm_defect_probe, which driver.c:53 places at the probe's load INSIDE wm_probe) no longer shadows the sized function
    that contains the pc. In an -O3 build that load is the function's first instruction, so the label and the function
    share an address and the label, sorted first, named the fault. Without a covering sized function the label still
    answers, as before."""
    def lookup(self, runtime_pc, code_start):
        pc = runtime_pc - code_start + self.base
        hit = None
        for addr, size, name in self.funcs:
            if addr <= pc < addr + max(size, 1):
                if size:
                    return name, pc - addr
                hit = hit or (name, pc - addr)
        return hit if hit else (None, None)


v.Symbols = _Symbols
BOOT5 = Path('<hdd>/capstone/trapk/fpga/boot5/ovl')
VEXEC = W / 'capstone/runtime/virtual/trap-vexec.sh'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cc(sdk, args, out):
    b = subprocess.run(['taskset', '-c', '16-27', 'python3', str(sdk / 'capstone-cc'), *args, '-o', str(out)],
                       capture_output=True, text=True)
    if b.returncode or not out.is_file():
        sys.exit(f'BUILD FAILED {out.name}: {(b.stderr or b.stdout)[:400]}')


def stage(a):
    corpus = a.corpus.resolve()
    decl = json.loads((corpus / 'corpus.json').read_text())
    config = (decl.get('arm_configurations') or {}).get(a.arm)
    spec = v.load_arms()[config]
    out = a.out; assert not out.exists(), out
    bindir = out / 'bin'; bindir.mkdir(parents=True)
    found = sorted(d for d in corpus.glob('[0-9][0-9]_*') if (d / 'case.c').is_file())
    plan, hosted = [], bool(a.prebuilt)
    controls_img = bindir / 'controls.dom'
    cc(a.sdk, ['-O0', str(R.CONTROLS_C)], controls_img)
    build = {'sdk': str(a.sdk), 'sdk_json_sha256': sha(a.sdk / 'sdk.json'), 'cc_args': a.cc_arg}
    if not hosted:
        assert corpus.name in R.CORPORA, corpus
        shared = corpus / 'shared'
        plan += [(f'control-{n}', controls_img, [n]) for n in spec['controls']]
        for d in found:
            img = bindir / f'{d.name}.dom'
            cc(a.sdk, ['-O0', '-DCORPUS_VIRTUAL', f'-I{shared}', str(d / 'case.c'), str(shared / 'driver.c'), *a.cc_arg], img)
            n = str(int(d.name[:2]))
            plan += [(f'{d.name}-fixed', img, ['fixed', n]), (f'{d.name}-buggy', img, ['buggy', n])]
        build['flags'] = ['-O0', '-DCORPUS_VIRTUAL']
    else:
        ad = R.HOSTED[corpus.name]; mode = ad['mode'][a.arm]; caseline = ad.get('format') == 'case-line'
        for b_ in (a.prebuilt, a.prebuilt_controls):
            why = R.cache_says(b_ / ad.get('cache_dir', ''), ad['cache'][a.arm], a.sdk)
            if why:
                sys.exit(f'CONTROL-FAILED {b_} is not the {a.arm} build: {why}')

        def program(b_, d):
            return b_ / (ad['program'].format(nn=d.name[:2]) if caseline else f'bin/{R.stem(d)}')
        port_controls = {}
        for d in sorted(x for x in (corpus / ad['controls_dir']).glob('[0-9][0-9]_*') if (x / 'case.c').is_file()):
            name = ad['control_names'][int(d.name[:2])]
            if name in spec['controls']:
                port_controls[name] = (d, program(a.prebuilt_controls, d))
        plan += [(f'control-{c}', controls_img, [c]) for c in spec['controls'] if c not in port_controls]
        plan += [(f'control-{name}', prog, R.port_control_argv(ad, a.arm, mode, str(int(d.name[:2]))))
                 for name, (d, prog) in port_controls.items()]

        def run_argv(which, n):
            if caseline:
                return [which, n, *ad['extra'][a.arm]]
            return [mode, n, 'fixed'] if which == 'fixed' else [mode, n, *ad['buggy'][a.arm]]
        for d in found:
            n = str(int(d.name[:2]))
            plan += [(f'{d.name}-fixed', program(a.prebuilt, d), run_argv('fixed', n)),
                     (f'{d.name}-buggy', program(a.prebuilt, d), run_argv('buggy', n))]
        build.update(prebuilt=str(a.prebuilt), prebuilt_controls=str(a.prebuilt_controls), mode=mode)
    # images under unique tar names (a hosted program has no suffix; two builds may share a stem)
    names, imgs = {}, {}
    for step, img, argv in plan:
        img = Path(img)
        if str(img) not in names:
            names[str(img)] = f'i{len(names):03d}-{img.name}'.replace('.dom', '') + '.dom'
            imgs[names[str(img)]] = img
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode='w', format=tarfile.USTAR_FORMAT) as t:
        for arc, img in imgs.items():
            ti = t.gettarinfo(str(img), arcname=arc); ti.uid = ti.gid = 0; ti.uname = ti.gname = ''; ti.mtime = 0
            ti.mode = 0o755
            with open(img, 'rb') as f:
                t.addfile(ti, f)
    xz = subprocess.run(['xz', '-9e', '--format=xz', '--check=crc32', '-c'], input=raw.getvalue(),
                        capture_output=True, check=True).stdout
    st = out / 'stage'; st.mkdir()
    (st / 'img.tar.xz').write_bytes(xz)
    shutil.copy2(VEXEC, st / 'capstone-vexec'); (st / 'capstone-vexec').chmod(0o755)
    L = ['#!/bin/sh', f'# {a.label}: {corpus.parent.name}/{corpus.name} arm {a.arm} ({config}), run-virtual-cases.py\'s plan on '
         'the trap route (nested lane, lineb-cases.py)',
         'S=$(cd "$(dirname "$0")" && pwd)',
         'mkdir -p /tmp/nt && { mountpoint -q /tmp/nt || mount -t tmpfs tmpfs /tmp/nt; } || exit 1',
         'rm -rf /tmp/nt/img && mkdir -p /tmp/nt/img && xzcat "$S/img.tar.xz" | tar -x -C /tmp/nt/img || exit 1',
         'cp "$S/capstone-vexec" /tmp/nt/capstone-vexec && chmod 755 /tmp/nt/capstone-vexec || exit 1',
         f'echo "@@CORPUS-STAGE {a.label} steps={len(plan)} per={a.per}"']
    for step, img, argv in plan:
        L += [f'echo "@@CASE-BEGIN {a.label} {step}"',
              'cd / && rm -rf /tmp/nt/r && mkdir -p /tmp/nt/r && cd /tmp/nt/r || exit 1',
              f'CAPSTONE_EXEC_DIAGNOSTICS=1 setsid /tmp/nt/capstone-vexec /tmp/nt/img/{names[str(Path(img))]} '
              f'{" ".join(argv)} < /dev/null 2>&1 & p=$!',
              f'( sleep {a.per}; kill -9 -$p 2>/dev/null && echo "@@CASE-TIMEOUT {a.label} {step}" ) & w=$!',
              'wait $p; rc=$?; kill $w 2>/dev/null; wait $w 2>/dev/null',
              f'echo "@@CASE-END {a.label} {step} rc=$rc"']
    L += ['cd / && rm -rf /tmp/nt/r /tmp/nt/img', f'echo "@@CORPUS-DONE {a.label}"', '']
    (st / 'run.sh').write_text('\n'.join(L)); (st / 'run.sh').chmod(0o755)
    pj = dict(label=a.label, corpus=str(corpus), arm=a.arm, configuration=config, hosted=hosted, build=build,
              steps=[dict(step=s_, image=str(Path(i)), tar=names[str(Path(i))], sha256=sha(i), argv=g) for s_, i, g in plan])
    (out / 'plan.json').write_text(json.dumps(pj, indent=1) + '\n')
    print(f'{a.label}: {len(plan)} steps, {len(imgs)} images, tar.xz {len(xz):,} B, controls {list(spec["controls"])}')


def ovl(a):
    out = a.out; assert not out.exists(), out
    out.mkdir(parents=True)
    for f in ('init', 'smoke.dom'):
        shutil.copy2(BOOT5 / f, out / f)
    (out / 'probes.list').write_text('')
    for k, sd in enumerate(a.stages):
        shutil.copytree(sd / 'stage', out / 'stages' / f'L{k:02d}' / 'stage')
    print(f'{out}: {len(a.stages)} stages')


# The board console splices kernel lines ("[ t] ...") and init's ticker ("TRAPTEST: tick t") into program lines.
# read-ticklog.py's own two rules cut every such fragment out of the whole capture, whole or mid-line, before any line
# is matched (as t3-read-board.py does); on a twin capture they remove only whole kernel lines.
FOREIGN = (re.compile(r'\[\s*\d+\.\d+\][^\n]*\n?'), re.compile(r'TRAPTEST: tick [0-9.]+\n?'))


def clean(t):
    for p in FOREIGN:
        t = p.sub('', t)
    return t


def runs_of(t, label):
    out = {}
    for m in re.finditer(r'^@@CASE-BEGIN %s (\S+)$' % re.escape(label), t, re.M):
        step = m.group(1)
        e = re.compile(r'^@@CASE-END %s %s rc=(\d+)$' % (re.escape(label), re.escape(step)), re.M).search(t, m.end())
        if not e:
            continue
        text, rc = t[m.end():e.start()], int(e.group(1))
        if '@@CASE-TIMEOUT' in text:
            text += '\n[runner] TIMEOUT\n'
        f = v.FAULT_LINE.search(text)
        res = {'kind': 'signal' if rc >= 128 else 'exit', 'value': rc - 128 if rc >= 128 else rc}
        if f:
            end = text.find('\n', f.start()); res['fault'] = text[f.start():end if end >= 0 else len(text)]
        out[step] = (text, res)
    return out


def read(a):
    t = clean(open(a.log, errors='replace').read().replace('\r', ''))
    allrows, bad = [], 0
    for sd in a.stages:
        pj = json.loads((sd / 'plan.json').read_text())
        label, corpus, arm = pj['label'], Path(pj['corpus']), pj['arm']
        spec = v.load_arms()[pj['configuration']]
        runs = runs_of(t, label)
        if not runs:
            print(f'ERROR {label}: no stage in the log'); sys.exit(2)
        missing = [s['step'] for s in pj['steps'] if s['step'] not in runs]
        if missing:
            print(f'ERROR {label}: {len(missing)} steps without an end line, first {missing[0]}'); sys.exit(2)
        img = {s['step']: Path(s['image']) for s in pj['steps']}
        found = sorted(d for d in corpus.glob('[0-9][0-9]_*') if (d / 'case.c').is_file())
        controls = []
        if not pj['hosted']:
            for name in spec['controls']:
                text, res = runs[f'control-{name}']
                controls.append(v.Control(name, R.observe_control(name, text, res), R.evidence_line(res, text)))
        else:
            ad = R.HOSTED[corpus.name]; mode = pj['build']['mode']; caseline = ad.get('format') == 'case-line'
            cdirs = {ad['control_names'][int(d.name[:2])]: d for d in (corpus / ad['controls_dir']).glob('[0-9][0-9]_*')
                     if (d / 'case.c').is_file()}
            for c in spec['controls']:
                text, res = runs[f'control-{c}']
                if c in cdirs and f'control-{c}' in img and img[f'control-{c}'].name != 'controls.dom':
                    d = cdirs[c]; prog = img[f'control-{c}']
                    if caseline:
                        o = R.observe(str(int(d.name[:2])), text, res, v.Symbols(LLVM, prog))
                    else:
                        o = R.observe_hosted(str(int(d.name[:2])), mode, text, res, v.Symbols(LLVM, prog),
                                             ad['probe'](d), ad['ready'], ad['done'], False)
                    seen = ('fault' if o.fault and o.reached and o.attribution == 'probe' else
                            'complete' if o.reached and o.completed else 'none')
                    controls.append(v.Control(c, seen, str(res.get('fault') or o.attribution_evidence or o.notes)[:160]))
                else:
                    controls.append(v.Control(c, R.observe_control(c, text, res), R.evidence_line(res, text)))
        for c in controls:
            print(f'{label} control {c.name:<16} {c.observed:<9} (expected {spec["controls"][c.name]})')
        tally = {}
        for d in found:
            n = str(int(d.name[:2]))
            ftext, fres = runs[f'{d.name}-fixed']; btext, bres = runs[f'{d.name}-buggy']
            sites = json.loads((d / 'case.json').read_text()).get('fault_sites') or ()
            image = img[f'{d.name}-buggy']
            if not pj['hosted']:
                if not R.fixed_ok(n, ftext, fres):
                    o = v.Observation(case=d.name, arm=arm, infra='control-failed',
                                      notes='the FIXED run did not print VERDICT FIXED and exit 0')
                else:
                    o = R.observe(n, btext, bres, v.Symbols(LLVM, image), sites)
            else:
                ok = R.fixed_ok(n, ftext, fres) if caseline else R.fixed_hosted(n, mode, ftext, fres, ad['done'])
                if not ok:
                    o = v.Observation(case=d.name, arm=arm, infra='control-failed',
                                      notes='the FIXED run of the same image did not finish with VERDICT FIXED and exit 0')
                elif caseline:
                    o = R.observe(n, btext, bres, v.Symbols(LLVM, image), sites)
                else:
                    o = R.observe_hosted(n, mode, btext, bres, v.Symbols(LLVM, image), ad['probe'](d), ad['ready'],
                                         ad['done'], bool(ad['buggy'][arm]), sites,
                                         R.label_addresses(LLVM, image, set(sites)))
            o.case, o.arm, o.image_sha256 = d.name, f'lineb-{arm}', sha(image)
            o.controls = list(controls)
            verdict = v.judge(o, spec)
            tally[verdict[0]] = tally.get(verdict[0], 0) + 1
            allrows.append(dict(label=label, corpus=f'{corpus.parent.name}/{corpus.name}', arm=arm, case=d.name,
                                verdict=verdict[0], reason=verdict[1], detail=verdict[2]))
            print(f'{label} {d.name[:52]:<52} {verdict[0]}{":" + verdict[1] if verdict[1] else ""}  {verdict[2][:80]}')
        print(f'TALLY {label} ' + ' '.join(f'{k}={n}' for k, n in sorted(tally.items())) + f' of {len(found)}')
    if a.json:
        Path(a.json).write_text(json.dumps(allrows, indent=1))


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = p.add_subparsers(dest='cmd', required=True)
s = sub.add_parser('stage')
s.add_argument('--corpus', type=Path, required=True); s.add_argument('--arm', required=True)
s.add_argument('--sdk', type=Path, required=True); s.add_argument('--label', required=True)
s.add_argument('--out', type=Path, required=True); s.add_argument('--prebuilt', type=Path)
s.add_argument('--prebuilt-controls', type=Path); s.add_argument('--cc-arg', action='append', default=[])
s.add_argument('--per', type=int, default=300)
o_ = sub.add_parser('ovl'); o_.add_argument('out', type=Path); o_.add_argument('stages', type=Path, nargs='+')
r_ = sub.add_parser('read'); r_.add_argument('log'); r_.add_argument('stages', type=Path, nargs='+'); r_.add_argument('--json')
a = p.parse_args()
{'stage': stage, 'ovl': ovl, 'read': read}[a.cmd](a)
