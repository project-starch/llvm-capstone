#!/usr/bin/env python3
"""make-stage-red.py (runtime lane, 2026-12-16): the board graders' reference stages for the two reduced-input rows.

The graders read each stage with run-stage.py against ROOT/<arm>/<bench>/plan.json, whose specdiff commands name SPEC's
train outputs. A -red row's outputs are not SPEC train's, so its plan points instead at the host-native references of the
reduced command (compiler lane, lpftrain/r0/reduce/ref, which the six -red twins equal byte for byte), copied into the
stage directory. Writes $CAPSTONE_HDD/trainlb/stage-red/{B5TL1,PLM}/<stage>-red/{plan.json,ref/}. Every other plan field
is the train plan's, asserted by diff. Refuses an existing output."""
import hashlib, json, os, shutil, sys
H = os.environ['CAPSTONE_HDD']; R = f'{H}/lpftrain/r0/reduce'; OUT = f'{H}/trainlb/stage-red'
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
for arm in ('B5TL1', 'PLM'):
    for st, kind in (('505.mcf_r-train-native', 'mcf'), ('557.xz_r-train-c0-native', 'xz')):
        src = json.load(open(f'{H}/trainlb/stage/{arm}/{st}/plan.json')); p = json.loads(json.dumps(src))
        d = f'{OUT}/{arm}/{st}-red'
        if os.path.exists(d): sys.exit(f'{d} exists')
        os.makedirs(f'{d}/ref')
        if kind == 'mcf':
            inp = f'{H}/lpftrain/ovl-red/505.mcf_r-train-native-red/stages/B5TL1-505.mcf_r-train-native-red/stage/in/inp.in'
            assert sha(inp) == sha(f'{R}/ref/mcf/inp.in'), 'the overlay inp.in is not the reference run input'
            p['inputs']['inp.in'] = sha(inp); names = ['inp.out', 'mcf.out']
        else:
            c = p['commands'][0]; a = c['argv']; assert a[2] == '40' and a[4] == '6356684', a
            a[2], a[4] = '16', '3065404'; c['output'], c['error'] = 'input.combined-16-8.out', 'input.combined-16-8.err'
            p['outputs'] = ['input.combined-16-8.err', 'input.combined-16-8.out']; names = ['input.combined-16-8.out']
        for n in names: shutil.copyfile(f'{R}/ref/{kind}/{n}', f'{d}/ref/{n}')
        hv = p['host_validation']; assert len(hv) == len(names), hv
        for v, n in zip(hv, names):
            assert v['argv'][-2].startswith('SPEC/benchspec/') and v['argv'][-2].endswith('/output/' + n.replace('16-8', '40-8')), v
            v['argv'][-2] = f'{d}/ref/{n}'; v['argv'][-1] = n; v['output'] = n + '.cmp'
        p['reduced'] = f'REDUCED INPUT (-red, not SPEC train); references = host-native outputs of the reduced command ({R}/ref/{kind})'
        changed = sorted(k for k in set(src) | set(p) if src.get(k) != p.get(k))
        assert set(changed) <= {'inputs', 'commands', 'outputs', 'host_validation', 'reduced'}, changed
        json.dump(p, open(f'{d}/plan.json', 'w'), indent=2); open(f'{d}/plan.json', 'a').write('\n')
        print(f'{arm}/{st}-red: fields changed {changed}; refs {[(n, sha(d + "/ref/" + n)[:16]) for n in names]}')
