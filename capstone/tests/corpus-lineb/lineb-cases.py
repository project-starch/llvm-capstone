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
  lineb-cases.py stage --engine sqlite --arm ARM --build B --label LABEL --out STAGEDIR [--per SECONDS]
      (v2) SQLite engine-repros, from a build-virtual.py build B (build.json): its own runner
      engine-repros/shared/run-virtual.py's plan (the arm's controls, control_<name>.dom with argv [stem]; each case's
      image with argv [its tag]; a case the builder marks not applicable has no run and reads out-of-denominator, as
      there). B's arm must be run-virtual.py's BUILD_ARM for ARM.
  lineb-cases.py stage --engine pymalloc --arm ARM --build B --controls-build C --label LABEL --out STAGEDIR
      (v2) CPython pymalloc-repros, from shared/build-cases.sh builds: its own runner
      runners/virtual/run-virtual.py's plan (controls/ first, then the cases, image bin/defect-NN, argv a one-event
      fixture naming case NN, made by that runner's fixture(), and a report path). Both builds' CMakeCache must carry
      PYMALLOC_SUBLET as the arm needs and the SDK given.
  lineb-cases.py stage --engine perl --arm ARM --build PERLD_ROOT --label LABEL --out STAGEDIR
      (v3) Perl release-differential, from a virtual-profile build-perl-domain.sh root: its own runner
      runners/virtual/run-virtual.py's plan (controls eval and shim, then each case's trigger as `perl NN.pl`, cwd the
      cases directory, PERL5LIB the build's lib and the corpus harness, both carried in the stage).
  lineb-cases.py stage --engine abr --arm virtual-malloc --build OUT --label LABEL --out STAGEDIR [--only NN,NN]
      (v4) CPython allocator-boundary-repros, from a `CPY_TEST_CAPI=1 build-virtual.sh cpython OUT` build: its own runner
      runners/virtual/run-virtual.py's plan (the JSON/GC workload, the arm's controls, each case's trigger through the
      runner's launch.py, and, as its collect pass does, each case's control_probe and negative_control.py), with
      PYTHONHOME the release's Lib compiled by the build's own native 3.13.7 (the runner's stage_stdlib, carried in the
      stage). Read with the runner's observe(), its control rule and attribute_by_control() over the recorded runs.
  lineb-cases.py stage --engine mruby --arm ARM --build MRBD_ROOT --label LABEL --out STAGEDIR
      (v5) mruby release-differential, from a virtual-profile build-mruby-domain.sh root and its probe/build-capi.sh
      drivers (MRBD_ROOT/capi): probe/run-virtual.py's plan (the port's scripts/smoke.rb with ARGV /tmp first, then each
      paper case: a trigger.rb as `mruby NN.rb`, a capi.c case as its capi-NN.dom). Only the cases MRUBY_PAPER names.
  lineb-cases.py juliet-stage --build B --helper JULIET_TIMEOUT --label LABEL --out STAGEDIR [--pairs 32]
      (v6) Juliet, from a juliet/build.py build B: juliet/run.py's plan, batch by batch (ok, both corpus controls,
      [randcheck], the batch's images with a case's good image before its bad one, both controls, ok, --stats), each
      program under `juliet-timeout STEP 10000 -- capstone-vexec IMAGE`, all batches in one stage. Each batch is
      bracketed by @@JBATCH-BEGIN/END, each step by @@CASE-BEGIN/END LABEL BATCH.STEP.
  lineb-cases.py juliet-read LOG CENSUS_STAGE [SEEDED_STAGE] --manifest M --juliet C --out DIR
      (v6) Writes run.py's observations.json for each stage from LOG (after clean(); each step's text through run.py's
      own observe(); a batch is completed when its END line is there, its serial sequence the steps that began), then
      runs juliet/judge.py unchanged on them, which writes DIR/<set>-verdicts.tsv and -summary.json.
      (v7) In the perl and mruby pair rules a run is MISSED only when it ENDED (see ended()); one that neither ended nor
      faulted with cause 25 is NO-READING. v6 read a signal death with no fault line as MISSED (battery-2.py's B control
      on Perl 07 showed it).
  lineb-cases.py ovl OUT STAGEDIR...
      An overlay: trapk/fpga/boot5's /init and smoke.dom, an empty probes.list, and the stages in the order given.
  lineb-cases.py read LOG STAGEDIR... [--json OUT]
      Per stage, the runner's own controls/rows/judge loop on the runs read from LOG; prints each control, each row and
      the tally. Exit 2 if a stage or a step is absent from the log.
      (v2) A stage made by --engine sqlite or --engine pymalloc is read with that corpus's own runner's observe(),
      control_seen() and the judge, after the same clean().
  stage --engine perl|abr ... --closure FILE
      (v8) For a board payload under the 26,000,000-byte cap: stage only the library files FILE lists (relative to the
      perl lib, or to CPython's Lib), the corpora's own board closures (perl: runners/virtual/board/lib-closure.txt, the
      runner's --lib-closure; CPython: results/2026-10-19-vp2-trimmed-pinned/stage-closure.txt, the runner's
      stage_stdlib closure). A file FILE names that the library lacks is an error. plan.json records the closure's
      sha256. A reading on a closure stage stands only beside a twin A/B against the full-library stage."""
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
_sq = importlib.util.spec_from_file_location('sqrv', W / 'capstone/bug-corpora/sqlite/engine-repros/shared/run-virtual.py')
SQ = importlib.util.module_from_spec(_sq); _sq.loader.exec_module(SQ)
_pl = importlib.util.spec_from_file_location('plrv', W / 'capstone/bug-corpora/perl/release-differential/runners/virtual/run-virtual.py')
PL = importlib.util.module_from_spec(_pl); _pl.loader.exec_module(PL)
# The paper's Perl cases (paper repo 443303c9 / bd753a96, the coverage table's comment: "Perl: release-differential
# 04,07,10 through free; 02,05 SV heads"), read by the corpus's registered rules (results/2026-10-11-virtual/
# PREDICTIONS.md): a system case is CAUGHT when virtual-malloc faults with cause 25 in one of its fault_sites; a nested
# case needs virtual-malloc to reach it and end with no fault (any exit), and is CAUGHT when virtual-nested-pools faults
# with cause 25.
PERL_SYSTEM, PERL_NESTED = ('04', '07', '10'), ('02', '05')
_mr = importlib.util.spec_from_file_location('mrrv', W / 'capstone/bug-corpora/mruby/release-differential/probe/run-virtual.py')
MR = importlib.util.module_from_spec(_mr); _mr.loader.exec_module(MR)
# mruby's paper cases. Nested 4: the GC-slot cases (02, 04, 05, 08: paper repo 443303c9's comment "04,05,08 GC slots",
# and 02, which results/2026-10-11-virtual reads cause 25 under patch 0008 against cause 24 without). System 6: of the
# temporal cases virtual-malloc catches with cause 25 (01, 03, 06, 09, 10, 11, 17), 443303c9's comment names five
# "through free" (03, 06, 09, 10, 11); which of 01 and 17 makes the paper's sixth is not recorded anywhere searched, so
# both are run and reported apart. A system case is CAUGHT when virtual-malloc faults with cause 25; a nested case when
# virtual-nested-pools faults with cause 25 and virtual-malloc does not (the matched pair, patch 0008 alone).
MRUBY_NESTED, MRUBY_SYSTEM, MRUBY_SIXTH = ('02', '04', '05', '08'), ('03', '06', '09', '10', '11'), ('01', '17')
MRUBY_PAPER = MRUBY_NESTED + MRUBY_SYSTEM + MRUBY_SIXTH
_ab = importlib.util.spec_from_file_location('abrv', W / 'capstone/bug-corpora/cpython/allocator-boundary-repros/runners/virtual/run-virtual.py')
AB = importlib.util.module_from_spec(_ab); _ab.loader.exec_module(AB)
_py = importlib.util.spec_from_file_location('pyrv', W / 'capstone/bug-corpora/cpython/pymalloc-repros/runners/virtual/run-virtual.py')
PY = importlib.util.module_from_spec(_py); _py.loader.exec_module(PY)
assert SQ.v is v and PY.v is v, 'the runners must share one verdicts module (and so one Symbols)'
BOOT5 = Path('<hdd>/capstone/trapk/fpga/boot5/ovl')
VEXEC = W / 'capstone/runtime/virtual/trap-vexec.sh'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cc(sdk, args, out):
    b = subprocess.run(['taskset', '-c', '16-27', 'python3', str(sdk / 'capstone-cc'), *args, '-o', str(out)],
                       capture_output=True, text=True)
    if b.returncode or not out.is_file():
        sys.exit(f'BUILD FAILED {out.name}: {(b.stderr or b.stdout)[:400]}')


def plan_sqlite(a):
    corpus = SQ.CORPUS
    build = json.loads((a.build / 'build.json').read_text())
    if build.get('arm') != SQ.BUILD_ARM[a.arm]:
        sys.exit(f'CONTROL-FAILED {a.build} is arm {build.get("arm")!r}, {a.arm} needs {SQ.BUILD_ARM[a.arm]!r}')
    config = json.loads((corpus / 'corpus.json').read_text())['arm_configurations'][a.arm]
    spec = v.load_arms()[config]
    plan = []
    for name in spec['controls']:
        stem = 'control_' + name.replace('-', '_')
        plan.append((f'control-{name}', a.build / f'{stem}.dom', [stem]))
    for d in sorted(x for x in corpus.glob('[0-9][0-9]_*') if (x / 'case.c').is_file()):
        if d.name in build.get('not_applicable', []):
            continue
        plan.append((d.name, a.build / f'{d.name}.dom', [build['cases'][d.name]['tag']]))
    meta = dict(build=str(a.build), build_json_sha256=sha(a.build / 'build.json'), sdk=build['sdk'],
                not_applicable=build.get('not_applicable', []))
    return corpus, config, spec, plan, {}, meta


def plan_pymalloc(a):
    corpus = PY.CORPUS
    config = json.loads((corpus / 'corpus.json').read_text())['arm_configurations'][a.arm]
    spec = v.load_arms()[config]
    for b_ in (a.build, a.controls_build):
        cache = (b_ / 'work/00/CMakeCache.txt').read_text()
        m = re.search(r'^PYMALLOC_SUBLET:BOOL=(\S+)', cache, re.M); sd = re.search(r'^CAPSTONE_SDK:PATH=(\S+)', cache, re.M)
        if (m.group(1) if m else 'OFF') != PY.SUBLET[a.arm] or not sd or Path(sd.group(1)).resolve() != a.sdk.resolve():
            sys.exit(f'CONTROL-FAILED {b_} is not arm {a.arm}\'s build (PYMALLOC_SUBLET={PY.SUBLET[a.arm]}, SDK {a.sdk})')
    plan, extra = [], {}
    for kind, b_, root in (('control', a.controls_build, corpus / 'controls'), ('case', a.build, corpus)):
        for d in sorted(x for x in root.glob('[0-9][0-9]_*') if (x / 'case.c').is_file()):
            n = int(d.name[:2]); fx = f'pym-fixture-{n:02d}.bin'; extra[fx] = PY.fixture(n)
            step = f'control-{d.name.split("_", 2)[2].replace("_", "-")}' if kind == 'control' else d.name
            plan.append((step, b_ / 'bin' / f'defect-{n:02d}', [f'/tmp/nt/img/{fx}', '/tmp/nt/r/pym-report.bin']))
    return corpus, config, spec, plan, extra, dict(build=str(a.build), controls_build=str(a.controls_build))


def plan_perl(a):
    corpus = PL.CORPUS
    root = a.build.resolve(); image = root / 'src/perl-5.36.3/perl'; lib = root / 'src/perl-5.36.3/lib'
    assert image.is_file() and lib.is_dir(), root
    extra = {}
    if a.closure:                              # the runner's stage_library(closure): only the listed lib files
        for rel in a.closure.read_text().split():
            if not (lib / rel).is_file():
                sys.exit(f'--closure {a.closure}: {rel} is not a file under {lib}')
            extra[f'perl-lib/{rel}'] = (lib / rel).read_bytes()
    else:
        for f in sorted(lib.rglob('*')):
            if f.is_file() and f.suffix not in ('.o', '.a'):
                extra[f'perl-lib/{f.relative_to(lib)}'] = f.read_bytes()
    extra['perl-harness/shim.pl'] = (corpus / 'harness/shim.pl').read_bytes()
    env = {'PERL5LIB': '/tmp/nt/img/perl-lib:/tmp/nt/img/perl-harness'}
    run = dict(env=env, cwd='/tmp/nt/img/perl-cases')
    plan = [('control-eval', image, ['-e', "'print 6*7, \"\\n\"'"], run),
            ('control-shim', image, ['-e', "'require \"shim.pl\"; ok(1); print \"SHIMOK\\n\"'"], run)]
    for d in sorted(corpus.glob('[0-9][0-9]_*')):
        claims = json.loads((d / 'case.json').read_text())
        extra[f'perl-cases/{d.name[:2]}.pl'] = (d / claims['trigger']).read_bytes()
        plan.append((d.name, image, [f'/tmp/nt/img/perl-cases/{d.name[:2]}.pl'], run))
    return corpus, 'perl-' + a.arm, {'controls': {'eval': 'complete', 'shim': 'complete'}}, plan, extra, \
        dict(build=str(root), image_sha256=sha(image), **closure_meta(a))


def closure_meta(a):
    return {'closure': str(a.closure), 'closure_sha256': sha(a.closure)} if getattr(a, 'closure', None) else {}


def plan_abr(a):
    corpus = AB.CORPUS
    config = json.loads((corpus / 'corpus.json').read_text())['arm_configurations'][a.arm]
    spec = v.load_arms()[config]
    manifest = json.loads((a.build / 'image/manifest.json').read_text())
    image = a.build / 'image/cpython.dom'
    if manifest.get('profile') != 'virtual' or manifest.get('nested') != AB.NESTED[a.arm] or not image.is_file():
        sys.exit(f'CONTROL-FAILED {a.build} is not arm {a.arm}\'s build')
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix='abr-stdlib-'))
    if a.closure:                              # stage_stdlib copies a closure without checking; check here
        lib = a.build / 'source/src/Python-3.13.7/Lib'
        bad = [r for r in a.closure.read_text().split() if not (lib / r).is_file()]
        if bad:
            sys.exit(f'--closure {a.closure}: {bad[:3]} not files under {lib}')
    AB.stage_stdlib(a.build, tmp, a.closure)   # the runner's own staging: Lib (or the closure), sysconfigdata, compileall
    extra = {}
    for f in sorted((tmp / 'cpy').rglob('*')):
        if f.is_file() and f.name != '.staged-from':
            extra[f'cpy/{f.relative_to(tmp / "cpy")}'] = f.read_bytes()
    shutil.rmtree(tmp)
    extra['abr/workload.py'] = AB.WORKLOAD.encode()
    env = {'PYTHONHOME': '/tmp/nt/img/cpy'}
    plan = [('workload', image, ['-S', '-c', '"$(cat /tmp/nt/img/abr/workload.py)"'], dict(env=env))]
    env = {'PYTHONHOME': '/tmp/nt/img/cpy', 'PYTHONDONTWRITEBYTECODE': '1'}

    def script(directory, name, tag):
        for f in directory.glob('*.py'):
            extra[f'abr/{tag}/{f.name}'] = f.read_bytes()
        extra[f'abr/{tag}/launch.py'] = AB.LAUNCH.encode()
        plan.append((tag, image, ['launch.py', name], dict(env=env, cwd=f'/tmp/nt/img/abr/{tag}')))
    for name in spec['controls']:
        script(corpus / 'controls', 'control_' + name.replace('-', '_') + '.py', f'control-{name}')
    only = set(a.only.split(',')) if a.only else None
    for d in sorted(corpus.glob('[0-9][0-9]_*')):
        if only and d.name[:2] not in only:
            continue
        claims = json.loads((d / 'case.json').read_text())
        script(d, claims['trigger'], d.name)
        if claims.get('control_probe'):
            script(d, claims['control_probe'], d.name + '-probe')
        if (d / 'negative_control.py').is_file():
            script(d, 'negative_control.py', d.name + '-control')
    return corpus, config, spec, plan, extra, dict(build=str(a.build), image_sha256=sha(image), only=sorted(only or []),
                                                   manifest={k: manifest.get(k) for k in ('profile', 'nested', 'image_sha256')},
                                                   **closure_meta(a))


def plan_mruby(a):
    corpus = MR.CORPUS
    root = a.build.resolve()
    image = root / 'src/mruby/build/capstone/bin/mruby'
    assert image.is_file(), image
    extra = {'mruby-cases/smoke.rb': (MR.REPO / 'capstone/ports/mruby/app/scripts/smoke.rb').read_bytes()}
    plan = [('control-smoke', image, ['/tmp/nt/img/mruby-cases/smoke.rb', '/tmp'])]
    for d in sorted(corpus.glob('[0-9][0-9]_*')):
        if d.name[:2] not in MRUBY_PAPER:
            continue
        claims = json.loads((d / 'case.json').read_text()); trigger = d / claims['trigger']
        if trigger.suffix == '.c':
            drv = root / 'capi' / f'capi-{d.name[:2]}.dom'
            assert drv.is_file(), drv
            plan.append((d.name, drv, []))
        else:
            extra[f'mruby-cases/{d.name[:2]}.rb'] = trigger.read_bytes()
            plan.append((d.name, image, [f'/tmp/nt/img/mruby-cases/{d.name[:2]}.rb']))
    return corpus, 'mruby-' + a.arm, {'controls': {'smoke': 'complete'}}, plan, extra, dict(build=str(root), image_sha256=sha(image))


def stage(a):
    if a.engine == 'mruby':
        assert not a.out.exists(), a.out
        corpus, config, spec, plan, extra, meta = plan_mruby(a)
        return write_stage(a, corpus, config, spec, plan, extra, meta, hosted=False)
    if a.engine == 'abr':
        assert not a.out.exists(), a.out
        corpus, config, spec, plan, extra, meta = plan_abr(a)
        return write_stage(a, corpus, config, spec, plan, extra, meta, hosted=False)
    if a.engine == 'perl':
        assert not a.out.exists(), a.out
        corpus, config, spec, plan, extra, meta = plan_perl(a)
        return write_stage(a, corpus, config, spec, plan, extra, meta, hosted=False)
    if a.engine != 'rvc':
        assert not a.out.exists(), a.out
        corpus, config, spec, plan, extra, meta = (plan_sqlite if a.engine == 'sqlite' else plan_pymalloc)(a)
        return write_stage(a, corpus, config, spec, plan, extra, meta, hosted=False)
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
    return write_stage(a, corpus, config, spec, plan, {}, build, hosted)


def write_stage(a, corpus, config, spec, plan, extra, build, hosted):
    out = a.out
    if not out.exists():
        out.mkdir(parents=True)
    # images under unique tar names (a hosted program has no suffix; two builds may share a stem)
    names, imgs = {}, {}
    for step, img, argv, *_ in plan:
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
        for arc, data in sorted(extra.items()):
            ti = tarfile.TarInfo(arc); ti.size = len(data); ti.mode = 0o644
            t.addfile(ti, io.BytesIO(data))
    xz = subprocess.run(['xz', '-9e', '--format=xz', '--check=crc32', '-c'], input=raw.getvalue(),
                        capture_output=True, check=True).stdout
    st = out / 'stage'; st.mkdir()
    (st / 'img.tar.xz').write_bytes(xz)
    shutil.copy2(VEXEC, st / 'capstone-vexec'); (st / 'capstone-vexec').chmod(0o755)
    runner = {'rvc': "run-virtual-cases.py's", 'sqlite': "engine-repros/shared/run-virtual.py's",
              'perl': "perl/release-differential/runners/virtual/run-virtual.py's",
              'abr': "allocator-boundary-repros/runners/virtual/run-virtual.py's",
              'mruby': "mruby/release-differential/probe/run-virtual.py's",
              'pymalloc': "pymalloc-repros/runners/virtual/run-virtual.py's"}[a.engine]
    L = ['#!/bin/sh', f'# {a.label}: {corpus.parent.name}/{corpus.name} arm {a.arm} ({config}), {runner} plan on '
         'the trap route (nested lane, lineb-cases.py)',
         'S=$(cd "$(dirname "$0")" && pwd)',
         'mkdir -p /tmp/nt && { mountpoint -q /tmp/nt || mount -t tmpfs tmpfs /tmp/nt; } || exit 1',
         'rm -rf /tmp/nt/img && mkdir -p /tmp/nt/img && xzcat "$S/img.tar.xz" | tar -x -C /tmp/nt/img || exit 1',
         'cp "$S/capstone-vexec" /tmp/nt/capstone-vexec && chmod 755 /tmp/nt/capstone-vexec || exit 1',
         f'echo "@@CORPUS-STAGE {a.label} steps={len(plan)} per={a.per}"']
    for step, img, argv, *run in plan:
        run = run[0] if run else {}
        envs = ''.join(f'{k}={v_} ' for k, v_ in sorted(run.get('env', {}).items()))
        L += [f'echo "@@CASE-BEGIN {a.label} {step}"',
              'cd / && rm -rf /tmp/nt/r && mkdir -p /tmp/nt/r && cd ' + run.get('cwd', '/tmp/nt/r') + ' || exit 1',
              f'CAPSTONE_EXEC_DIAGNOSTICS=1 {envs}setsid /tmp/nt/capstone-vexec /tmp/nt/img/{names[str(Path(img))]} '
              f'{" ".join(argv)} < /dev/null 2>&1 & p=$!',
              f'( sleep {a.per}; kill -9 -$p 2>/dev/null && echo "@@CASE-TIMEOUT {a.label} {step}" ) & w=$!',
              'wait $p; rc=$?; kill $w 2>/dev/null; wait $w 2>/dev/null',
              f'echo "@@CASE-END {a.label} {step} rc=$rc"']
    L += ['cd / && rm -rf /tmp/nt/r /tmp/nt/img', f'echo "@@CORPUS-DONE {a.label}"', '']
    (st / 'run.sh').write_text('\n'.join(L)); (st / 'run.sh').chmod(0o755)
    pj = dict(label=a.label, corpus=str(corpus), arm=a.arm, configuration=config, hosted=hosted, build=build,
              engine=a.engine, extra={k: hashlib.sha256(x).hexdigest() for k, x in extra.items()},
              steps=[dict(step=s_, image=str(Path(i)), tar=names[str(Path(i))], sha256=sha(i), argv=g, run=(r[0] if r else {}))
                     for s_, i, g, *r in plan])
    (out / 'plan.json').write_text(json.dumps(pj, indent=1) + '\n')
    print(f'{a.label}: {len(plan)} steps, {len(imgs)} images, {len(extra)} files, tar.xz {len(xz):,} B, '
          f'controls {list(spec["controls"])}')


JUL = W / 'capstone/bug-corpora/juliet'
JPLATFORM = {'route': 'B5b-2 trap route, QEMU twin (lineb-cases.py juliet-stage)'}


def juliet_stage(a):
    out = a.out; assert not out.exists(), out
    build = json.loads((a.build / 'build.json').read_text()); img = a.build / 'img'
    rank = {'good': 0, 'bad': 1}
    images = sorted((i for i in build['images'] if i['ok']), key=lambda i: (i['case'], rank[i['arm']], i['seed_pattern'] or ''))
    per = 2 * a.pairs
    chunks = [images[k:k + per] for k in range(0, len(images), per)]
    raw = io.BytesIO(); files = {}
    for n, h in build['support_images'].items():
        assert sha(img / f'{n}.dom') == h, n; files[f'images/{n}.dom'] = img / f'{n}.dom'
    for i in images:
        assert sha(img / f'{i["image"]}.dom') == i['sha256'], i['image']; files[f'images/{i["image"]}.dom'] = img / f'{i["image"]}.dom'
    files['juliet-timeout'] = a.helper
    with tarfile.open(fileobj=raw, mode='w', format=tarfile.USTAR_FORMAT) as t:
        for arc, f in sorted(files.items()):
            ti = t.gettarinfo(str(f), arcname=arc); ti.uid = ti.gid = 0; ti.uname = ti.gname = ''; ti.mtime = 0; ti.mode = 0o755
            with open(f, 'rb') as fh:
                t.addfile(ti, fh)
    xz = subprocess.run(['xz', '-9e', '--format=xz', '--check=crc32', '-c'], input=raw.getvalue(), capture_output=True, check=True).stdout
    st = out / 'stage'; st.mkdir(parents=True)
    (st / 'img.tar.xz').write_bytes(xz)
    shutil.copy2(VEXEC, st / 'capstone-vexec'); (st / 'capstone-vexec').chmod(0o755)
    L = ['#!/bin/sh', f'# {a.label}: Juliet {build["set"]} ({build["mode"]}), juliet/run.py\'s batches on the trap route (nested lane, lineb-cases.py)',
         'S=$(cd "$(dirname "$0")" && pwd)',
         'mkdir -p /tmp/nt && { mountpoint -q /tmp/nt || mount -t tmpfs tmpfs /tmp/nt; } || exit 1',
         'rm -rf /tmp/nt/img && mkdir -p /tmp/nt/img && xzcat "$S/img.tar.xz" | tar -x -C /tmp/nt/img || exit 1',
         'cp "$S/capstone-vexec" /tmp/nt/img/capstone-vexec && chmod 755 /tmp/nt/img/capstone-vexec || exit 1',
         f'echo "@@CORPUS-STAGE {a.label} batches={len(chunks)} images={len(images)}"']
    plans = []
    for b, chunk in enumerate(chunks):
        bname = f'batch{b:03d}'; plan = []

        def step(name, image, args='', item=None):
            plan.append(dict(step=name, image=image, item=item))
            L.extend([f'echo "@@CASE-BEGIN {a.label} {bname}.{name}"',
                      'cd /tmp/nt/img || exit 1',
                      f'CAPSTONE_EXEC_DIAGNOSTICS=1 ./juliet-timeout {name} {a.limit_ms} -- ./capstone-vexec ./images/{image}.dom {args} < /dev/null 2>&1',
                      f'echo "@@CASE-END {a.label} {bname}.{name} rc=$?"'])
        L.append(f'echo "@@JBATCH-BEGIN {a.label} {bname}"')
        step('ok-0', 'ok'); step('ctl-bounds-0', 'controls', 'bounds-malloc'); step('ctl-uaf-0', 'controls', 'uaf-malloc')
        if 'randcheck' in build['support_images']:
            step('randcheck', 'randcheck')
        for k, i in enumerate(chunk):
            step(f's{k:03d}', i['image'], item=i)
        step('ctl-bounds-1', 'controls', 'bounds-malloc'); step('ctl-uaf-1', 'controls', 'uaf-malloc'); step('ok-1', 'ok')
        L.extend([f'echo "@@CASE-BEGIN {a.label} {bname}.stats"', './capstone-vexec --stats 2>&1',
                  f'echo "@@CASE-END {a.label} {bname}.stats rc=$?"', f'echo "@@JBATCH-END {a.label} {bname}"'])
        plans.append(dict(batch=bname, plan=plan))
    L += ['cd / && rm -rf /tmp/nt/img', f'echo "@@CORPUS-DONE {a.label}"', '']
    (st / 'run.sh').write_text('\n'.join(L)); (st / 'run.sh').chmod(0o755)
    (out / 'plan.json').write_text(json.dumps(dict(label=a.label, engine='juliet', build=str(a.build.resolve()),
        build_json_sha256=sha(a.build / 'build.json'), helper_sha256=sha(a.helper), limit_ms=a.limit_ms,
        batches=plans), indent=1) + '\n')
    print(f'{a.label}: {len(chunks)} batches, {len(images)} images, tar.xz {len(xz):,} B')


def juliet_read(a):
    sys.path.insert(0, str(JUL))
    _ru = importlib.util.spec_from_file_location('julrun', JUL / 'run.py'); RU = importlib.util.module_from_spec(_ru)
    _ru.loader.exec_module(RU)
    t = clean(open(a.log, errors='replace').read().replace('\r', ''))
    dirs = []
    for sd, kind in zip(a.stages, ('census', 'seeded')):
        pj = json.loads((sd / 'plan.json').read_text()); label = pj['label']
        build = json.loads((Path(pj['build']) / 'build.json').read_text())
        assert sha(Path(pj['build']) / 'build.json') == pj['build_json_sha256'], 'the build changed since the stage was made'
        runs = runs_of(t, label)
        if not runs:
            print(f'ERROR {label}: no stage in the log'); sys.exit(2)
        batches, steps_out = [], []
        for b in pj['batches']:
            bn = b['batch']
            seq = re.findall(r'^@@CASE-BEGIN %s %s\.(\S+)$' % (re.escape(label), re.escape(bn)), t, re.M)
            done = bool(re.search(r'^@@JBATCH-END %s %s$' % (re.escape(label), re.escape(bn)), t, re.M))
            for x in b['plan']:
                text, res = runs.get(f'{bn}.{x["step"]}', ('', {'kind': 'none'}))
                if 'kind' in res and res['kind'] != 'none':
                    res = {'kind': res['kind'], 'value': res['value']}
                h = build['support_images'][x['image']] if x['item'] is None else x['item']['sha256']
                rec = {'batch': bn, 'step': x['step'], 'image': x['image'], 'sha256': h, **RU.observe(text, res)}
                if x['item']:
                    i = x['item']
                    rec.update(case=i['case'], cwe=i['cwe'], arm=i['arm'], seed_pattern=i['seed_pattern'], twin_family=i.get('twin'))
                steps_out.append(rec)
            batches.append(dict(batch=bn, plan=[x['step'] for x in b['plan']], serial_sequence=seq, completed=done,
                                wall_s=None, stats=None))
        d = a.out / f'run-{kind}'; d.mkdir(parents=True, exist_ok=False)
        (d / 'observations.json').write_text(json.dumps(dict(set=build['set'], mode=build['mode'], wall_s=None,
            limit_ms=pj['limit_ms'], helper_sha256=pj['helper_sha256'], runner_sha256=sha(Path(__file__)),
            cc_sha256=build['cc_sha256'], platform=JPLATFORM, batches=batches, steps=steps_out), indent=0))
        print(f'{label}: {len(batches)} batches ({sum(b_["completed"] for b_ in batches)} completed), {len(steps_out)} steps -> {d}')
        dirs.append((kind, Path(pj['build']), d))
    cmd = ['python3', str(JUL / 'judge.py'), '--manifest', str(a.manifest), '--juliet', str(a.juliet),
           '--build', str(dirs[0][1]), '--run', str(dirs[0][2]), '--llvm-bin', str(LLVM), '--out', str(a.out / 'results')]
    if len(dirs) > 1:
        cmd += ['--seeded-build', str(dirs[1][1]), '--seeded-run', str(dirs[1][2])]
    r = subprocess.run(cmd)
    sys.exit(r.returncode)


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
    perl = {}
    for sd in a.stages:
        pj = json.loads((sd / 'plan.json').read_text())
        if pj.get('engine') in ('perl', 'mruby'):
            runs = runs_of(t, pj['label'])
            if not runs:
                print(f'ERROR {pj["label"]}: no stage in the log'); sys.exit(2)
            missing = [s_['step'] for s_ in pj['steps'] if s_['step'] not in runs]
            if missing:
                print(f'ERROR {pj["label"]}: {len(missing)} steps without an end line, first {missing[0]}'); sys.exit(2)
            perl[(pj['engine'], pj['arm'])] = (pj, runs)
            continue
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
        if pj.get('engine', 'rvc') != 'rvc':
            allrows += read_engine(pj, spec, runs, img, found, label, corpus, arm)
            continue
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
    for eng, fn in (('perl', read_perl), ('mruby', read_mruby)):
        sub = {arm: x for (e, arm), x in perl.items() if e == eng}
        if sub:
            allrows += fn(sub)
    if a.json:
        Path(a.json).write_text(json.dumps(allrows, indent=1))


def ended(kind):
    """(v7) A run that ENDED: completed, or an exit status. The stage reads the shell's $?, so an exit above 127 arrives
    as 'signalN' too (Perl's exit 255 reads signal127); a run is taken as ended there only when its text holds the
    launcher's own `capstone-exec: exit` line (outcome() is given that text, see out_ended). A timeout, a fault of
    another cause, or a signal with neither line is not an ending, so it is NO-READING, never MISSED."""
    return kind == 'completed' or kind.startswith('exit') or kind == 'ended'


def read_perl(perl):
    """(v3) Perl's paper cases by the registered rules (PERL_SYSTEM, PERL_NESTED above); both arms' controls must pass."""
    if set(perl) != {'virtual-malloc', 'virtual-nested-pools'}:
        print(f'ERROR perl: both arms are needed, have {sorted(perl)}'); sys.exit(2)
    out, rows, ok = {}, [], True
    for arm, (pj, runs) in perl.items():
        image = Path(pj['steps'][0]['image']); sym = v.Symbols(LLVM, image)
        te, re_ = runs['control-eval']; ts, rs = runs['control-shim']
        ce = '42' in te.split() and PL.outcome(te, re_, sym)[0] == 'completed'
        cs = 'SHIMOK' in ts and PL.outcome(ts, rs, sym)[0] == 'completed'
        ok &= ce and cs
        print(f'{pj["label"]} control eval {"ok" if ce else "FAILED"}, shim {"ok" if cs else "FAILED"}')
        for s_ in pj['steps']:
            if s_['step'].startswith('control-'):
                continue
            text, res = runs[s_['step']]
            o = PL.outcome(text, res, sym)
            if o[0].startswith('signal') and 'capstone-exec: exit ' in text and 'domain fault' not in text:
                o = ('ended',) + o[1:]
            out[(arm, s_['step'][:2])] = o + (s_['step'],)
    corpus = PL.CORPUS
    tally = {}
    for n in sorted(PERL_SYSTEM + PERL_NESTED):
        d = next(corpus.glob(f'{n}_*')); sites = json.loads((d / 'case.json').read_text()).get('fault_sites', [])
        mk, mc, mf, mh, _ = out[('virtual-malloc', n)]; pk, pc, pf, ph, _ = out[('virtual-nested-pools', n)]
        if not ok:
            verdict, why = 'NO-READING', 'control-failed'
        elif n in PERL_SYSTEM:
            if mk == 'fault' and mc == '25' and mf in sites:
                verdict, why = 'CAUGHT', f'virtual-malloc cause 25 in {mf} (a fault site)'
            elif mk == 'fault':
                verdict, why = 'NO-READING', f'virtual-malloc cause {mc} in {mf}, not cause 25 in a site'
            elif ended(mk):
                verdict, why = 'MISSED', f'virtual-malloc {mk} {mh[:40]}'
            else:
                verdict, why = 'NO-READING', f'virtual-malloc {mk} with no domain fault line: neither ended nor faulted'
        else:
            if mk == 'fault' or mk == 'timeout':
                verdict, why = 'NO-READING', f'no baseline: virtual-malloc {mk} {mc} {mf}'
            elif pk == 'fault' and pc == '25':
                verdict, why = 'CAUGHT', f'baseline {mk} ({mh[:30]}); virtual-nested-pools cause 25 in {pf}'
            elif ended(pk):
                verdict, why = 'MISSED', f'baseline {mk}; virtual-nested-pools {pk} {pc} {pf}'
            else:
                verdict, why = 'NO-READING', f'virtual-nested-pools {pk} {pc} {pf}: neither ended nor faulted with cause 25'
        layer = 'system' if n in PERL_SYSTEM else 'nested'
        tally[(layer, verdict)] = tally.get((layer, verdict), 0) + 1
        rows.append(dict(label='perl', corpus='perl/release-differential', arm='pair', case=d.name, layer=layer,
                         verdict=verdict, reason='', detail=why,
                         malloc=[mk, mc, mf, mh[:60]], pools=[pk, pc, pf, ph[:60]]))
        print(f'perl {d.name[:44]:<44} {layer:<6} {verdict:<10} {why[:90]}')
    print('TALLY perl ' + ' '.join(f'{l}/{vv}={k}' for (l, vv), k in sorted(tally.items())))
    return rows


def read_mruby(arms):
    """(v5) mruby's paper cases (MRUBY_* above): the smoke control on each arm, then the rule stated there."""
    if set(arms) != {'virtual-malloc', 'virtual-nested-pools'}:
        print(f'ERROR mruby: both arms are needed, have {sorted(arms)}'); sys.exit(2)
    out, ok = {}, True
    for arm, (pj, runs) in arms.items():
        steps = {s_['step']: Path(s_['image']) for s_ in pj['steps']}
        text, res = runs['control-smoke']
        sm = MR.outcome(text, res, v.Symbols(LLVM, steps['control-smoke']))
        good = sm[0] == 'completed' and 'SMOKE_DONE' in text
        ok &= good
        print(f'{pj["label"]} control smoke {sm[0]} {"SMOKE_DONE" if "SMOKE_DONE" in text else "no SMOKE_DONE"}')
        for step, image in steps.items():
            if step != 'control-smoke':
                text, res = runs[step]
                o = MR.outcome(text, res, v.Symbols(LLVM, image))
                if o[0].startswith('signal') and 'capstone-exec: exit ' in text and 'domain fault' not in text:
                    o = ('ended',) + o[1:]
                out[(arm, step[:2])] = o
    rows, tally = [], {}
    for n in sorted(MRUBY_PAPER):
        d = next(MR.CORPUS.glob(f'{n}_*'))
        mk, mc, mf, mh = out[('virtual-malloc', n)]; pk, pc, pf, ph = out[('virtual-nested-pools', n)]
        layer = 'nested' if n in MRUBY_NESTED else ('system' if n in MRUBY_SYSTEM else 'system-sixth?')
        if not ok:
            verdict, why = 'NO-READING', 'control-failed'
        elif n in MRUBY_NESTED:
            if mk == 'fault' and mc == '25':
                verdict, why = 'NO-READING', f'virtual-malloc already cause 25 in {mf}: not the patch\'s catch'
            elif pk == 'fault' and pc == '25':
                verdict, why = 'CAUGHT', f'pools cause 25 in {pf}; malloc {mk} {mc} {mf}'.strip()
            elif ended(pk):
                verdict, why = 'MISSED', f'pools {pk} {pc} {pf}; malloc {mk} {mc} {mf}'
            else:
                verdict, why = 'NO-READING', f'pools {pk} {pc} {pf}: neither ended nor faulted with cause 25'
        else:
            if mk == 'fault' and mc == '25':
                verdict, why = 'CAUGHT', f'virtual-malloc cause 25 in {mf}'
            elif ended(mk):
                verdict, why = 'MISSED', f'virtual-malloc {mk} {mc} {mf} {mh[:40]}'
            else:
                verdict, why = 'NO-READING', f'virtual-malloc {mk} {mc} {mf}: neither ended nor faulted with cause 25'
        tally[(layer, verdict)] = tally.get((layer, verdict), 0) + 1
        rows.append(dict(label='mruby', corpus='mruby/release-differential', arm='pair', case=d.name, layer=layer,
                         verdict=verdict, reason='', detail=why, malloc=[mk, mc, mf, mh[:60]], pools=[pk, pc, pf, ph[:60]]))
        print(f'mruby {d.name[:40]:<40} {layer:<13} {verdict:<10} {why[:90]}')
    print('TALLY mruby ' + ' '.join(f'{l}/{vv}={k}' for (l, vv), k in sorted(tally.items())))
    return rows


def read_abr(pj, spec, runs, img, label, corpus, arm):
    """(v4) allocator-boundary-repros, read as its runner reads: the workload gates everything, then the controls (the
    runner's own rule, CONTROL_SITES), then each case by observe() and, for a fault outside its sites,
    attribute_by_control(), whose run_script is pointed at the recorded runs of the same tags."""
    image = img['workload']; symbols = v.Symbols(LLVM, image)
    text, res = runs['workload']
    if 'CPYTHON-OK 1000' not in text:
        print(f'{label} workload FAILED: no case is a reading'); qualified = False
    else:
        print(f'{label} workload ok'); qualified = True
    controls = []
    for name in spec['controls']:
        text, res = runs[f'control-{name}']
        fault = v.domain_fault(res.get('fault') or '', symbols) or v.domain_fault(text, symbols)
        if f'CONTROL {name} mark' not in text:
            seen = 'none'
        elif fault:
            seen = 'fault' if fault.symbol in AB.CONTROL_SITES[name] else 'none'
        else:
            seen = 'complete' if f'CONTROL {name} RETURNED' in text else 'none'
        if not qualified:
            seen = 'none'
        controls.append(v.Control(name, seen, f'fault in {fault.symbol}' if fault else text.strip()[-160:]))
        print(f'{label} control {name:<16} {seen:<9} (expected {spec["controls"][name]})')
    AB.run_script = lambda a_, share, image_, d, script, tag: runs[tag]
    rows, tally = [], {}
    only = set(pj['build'].get('only') or [])
    for d in sorted(corpus.glob('[0-9][0-9]_*')):
        if only and d.name[:2] not in only:
            continue
        claims = json.loads((d / 'case.json').read_text())
        text, res = runs[d.name]
        o = AB.observe(text, res, symbols, set(claims.get('fault_sites', [])),
                       claims.get('memory_error_is_the_defect_why') if claims.get('memory_error_is_the_defect') else None)
        if o.fault and o.reached and not o.attribution and (d / 'negative_control.py').is_file():
            AB.attribute_by_control(None, None, image, d, o, symbols, claims.get('control_probe'))
        o.image_sha256 = sha(image)
        o.case, o.arm, o.controls = d.name, f'lineb-{arm}', list(controls)
        verdict = v.judge(o, spec)
        tally[verdict[0]] = tally.get(verdict[0], 0) + 1
        rows.append(dict(label=label, corpus=f'{corpus.parent.name}/{corpus.name}', arm=arm, case=d.name,
                         verdict=verdict[0], reason=verdict[1], detail=verdict[2]))
        print(f'{label} {d.name[:52]:<52} {verdict[0]}{":" + verdict[1] if verdict[1] else ""}  {verdict[2][:80]}')
    print(f'TALLY {label} ' + ' '.join(f'{k}={n}' for k, n in sorted(tally.items())) + f' of {len(rows)}')
    return rows


def read_engine(pj, spec, runs, img, found, label, corpus, arm):
    """(v2) A --engine sqlite|pymalloc stage, read with its corpus runner's own observe and controls."""
    if pj['engine'] == 'abr':
        return read_abr(pj, spec, runs, img, label, corpus, arm)
    controls, rows, tally = [], [], {}
    sqlite = pj['engine'] == 'sqlite'
    for name in spec['controls']:
        text, res = runs[f'control-{name}']
        sym = v.Symbols(LLVM, img[f'control-{name}'])
        if sqlite:
            seen = SQ.control_seen(name, text, res, sym)
        else:
            o = PY.observe(text, res, sym)
            seen = 'fault' if o.attribution == 'probe' else ('complete' if o.completed else 'none')
        controls.append(v.Control(name, seen, str(res.get('fault') or '')[:160]))
        print(f'{label} control {name:<16} {seen:<9} (expected {spec["controls"][name]})')
    na = set(pj['build'].get('not_applicable', []))
    for d in found:
        if d.name in na:
            o = v.Observation(case=d.name, arm=arm, infra='out-of-denominator',
                              notes='the builder marks it not applicable to this arm (it configures sqlite_heap itself)')
        else:
            text, res = runs[d.name]; image = img[d.name]
            if sqlite:
                tag = next(s['argv'][0] for s in pj['steps'] if s['step'] == d.name)
                sites = set(json.loads((d / 'case.json').read_text()).get('fault_sites', []))
                o = SQ.observe(tag, text, res, v.Symbols(LLVM, image), sites)
            else:
                o = PY.observe(text, res, v.Symbols(LLVM, image))
            o.image_sha256 = sha(image)
        o.case, o.arm, o.controls = d.name, f'lineb-{arm}', list(controls)
        verdict = v.judge(o, spec)
        tally[verdict[0]] = tally.get(verdict[0], 0) + 1
        rows.append(dict(label=label, corpus=f'{corpus.parent.name}/{corpus.name}', arm=arm, case=d.name,
                         verdict=verdict[0], reason=verdict[1], detail=verdict[2]))
        print(f'{label} {d.name[:52]:<52} {verdict[0]}{":" + verdict[1] if verdict[1] else ""}  {verdict[2][:80]}')
    print(f'TALLY {label} ' + ' '.join(f'{k}={n}' for k, n in sorted(tally.items())) + f' of {len(found)}')
    return rows


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = p.add_subparsers(dest='cmd', required=True)
s = sub.add_parser('stage')
s.add_argument('--corpus', type=Path); s.add_argument('--arm', required=True)
s.add_argument('--sdk', type=Path, required=True); s.add_argument('--label', required=True)
s.add_argument('--out', type=Path, required=True); s.add_argument('--prebuilt', type=Path)
s.add_argument('--prebuilt-controls', type=Path); s.add_argument('--cc-arg', action='append', default=[])
s.add_argument('--per', type=int, default=300)
s.add_argument('--engine', choices=('rvc', 'sqlite', 'pymalloc', 'perl', 'abr', 'mruby'), default='rvc')
s.add_argument('--only')
s.add_argument('--build', type=Path); s.add_argument('--controls-build', type=Path)
s.add_argument('--closure', type=Path)
j_ = sub.add_parser('juliet-stage'); j_.add_argument('--build', type=Path, required=True)
j_.add_argument('--helper', type=Path, required=True); j_.add_argument('--label', required=True)
j_.add_argument('--out', type=Path, required=True); j_.add_argument('--pairs', type=int, default=32)
j_.add_argument('--limit-ms', type=int, default=10000)
jr = sub.add_parser('juliet-read'); jr.add_argument('log'); jr.add_argument('stages', type=Path, nargs='+')
jr.add_argument('--manifest', type=Path, required=True); jr.add_argument('--juliet', type=Path, required=True)
jr.add_argument('--out', type=Path, required=True)
o_ = sub.add_parser('ovl'); o_.add_argument('out', type=Path); o_.add_argument('stages', type=Path, nargs='+')
r_ = sub.add_parser('read'); r_.add_argument('log'); r_.add_argument('stages', type=Path, nargs='+'); r_.add_argument('--json')
a = p.parse_args()
{'stage': stage, 'ovl': ovl, 'read': read, 'juliet-stage': juliet_stage, 'juliet-read': juliet_read}[a.cmd](a)
