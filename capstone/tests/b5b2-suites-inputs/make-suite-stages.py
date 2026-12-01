#!/usr/bin/env python3
"""make-suite-stages.py IMAGES OUT [--group NAME] [--programs LIST]: the board overlay of b5b2-suites-2026-11-30 (runtime/b5b2-linux
109370cec879) for one group: runtime's Full campaign init (SP-B5TL1-g2i/ovl: init, probes.list, smoke.dom), then two stages
in /stages.order:
  1. SU-ctrprobe: the compiler lane's ctrprobe2, the .dom and the plain build, each run twice (four slope repeats each),
     from a tmpfs; its rc lines are @@CTRPROBE ... rc=N, and the stage always exits 0 (the hpmcounter3 read ends each run
     with SIGILL by design);
  2. SU-<group>: every program of the group (IMAGES/<p>.K0.dom), P1's schedule from capstone/benchmarks/virtual/board/
     make-kits.py unchanged: 4 processes of args "1 5", the non-reentrant programs (nonreentrant.txt) 11 of "0 1", program
     order shuffled by Random(seed + 0); one arm per boot (the arm is the seal), so each process is
     "@@PERF-BEGIN n prog B5TL1 proc K0" .. "@@PERF-END n prog B5TL1 proc K0 rc=N stderr_lines=N", run directly (dom_binfmt,
     no launcher) from a private tmpfs, and the stage ends "@@PERF-<GROUP>-DONE".
The stage bound is 3 x the kit's cost model (make-kits.py plan(): procs x (10.7 + (w+i) x 1.6) s), as the PREREG says.
Writes OUT/ovl, OUT/steps.tsv, OUT/images.sha256."""
import argparse, csv, hashlib, os, random, shutil
ap = argparse.ArgumentParser()
ap.add_argument('images'); ap.add_argument('out')
ap.add_argument('--group', default='su1'); ap.add_argument('--programs', help='one name per line (default: every K0 image)')
ap.add_argument('--seed', type=int, default=20261026)
ap.add_argument('--kit', required=True, help='the K0-only kit copy (nonreentrant.txt)')
ap.add_argument('--ctr', required=True, help='the directory holding ctrprobe2.strip.dom and ctrprobe2.plain')
ap.add_argument('--campaign-ovl', required=True, help="runtime's SP-B5TL1-g2i/ovl (init, probes.list, smoke.dom)")
a = ap.parse_args()
rows = [r for r in csv.DictReader(open(f'{a.images}/images.tsv'), delimiter='\t') if r['K'] == '0']
allp = [r['program'] for r in rows]
progs = [l.split()[0] for l in open(a.programs) if l.strip() and not l.startswith('#')] if a.programs else allp
missing = [p for p in progs if p not in allp]
assert not missing, missing
nonre = {l.split()[0] for l in open(f'{a.kit}/nonreentrant.txt') if l.strip() and not l.startswith('#')}
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
ovl = f'{a.out}/ovl'
if os.path.exists(a.out): shutil.rmtree(a.out)
os.makedirs(f'{ovl}/stages')
for f in ('init', 'probes.list', 'smoke.dom'): shutil.copy2(f'{a.campaign_ovl}/{f}', f'{ovl}/{f}')
# stage 1: the counter probe
cs = f'{ovl}/stages/SU-ctrprobe/stage'; os.makedirs(cs)
shutil.copy2(f'{a.ctr}/ctrprobe2.strip.dom', f'{cs}/ctrprobe2.dom'); shutil.copy2(f'{a.ctr}/ctrprobe2.plain', f'{cs}/ctrprobe2.plain')
for f in ('ctrprobe2.dom', 'ctrprobe2.plain'): os.chmod(f'{cs}/{f}', 0o755)
open(f'{cs}/run.sh', 'w').write(
    '# SU-ctrprobe (b5b2-suites PREREG): the counters\' slope check, first stage of every boot. Always exits 0.\n'
    'S=$(dirname "$0")\nmkdir -p /tmp/suctr && { mountpoint -q /tmp/suctr || mount -t tmpfs tmpfs /tmp/suctr; } && cd /tmp/suctr || { echo "@@CTRPROBE setup-failed"; exit 0; }\n'
    'cp "$S/ctrprobe2.dom" "$S/ctrprobe2.plain" . && chmod 755 ctrprobe2.dom ctrprobe2.plain\n'
    'for r in 1 2; do for b in ctrprobe2.dom ctrprobe2.plain; do\n'
    '  echo "@@CTRPROBE-BEGIN $b $r"; ./$b; echo "@@CTRPROBE-END $b $r rc=$?"\n'
    'done; done\nexit 0\n')
# stage 2: the group
info, t_all = {}, 0.0
for p in progs:
    procs, args = (11, '0 1') if p in nonre else (4, '1 5')
    w, i = map(int, args.split()); t = procs * (10.7 + (w + i) * 1.6); info[p] = (procs, args); t_all += t
order = list(progs); random.Random(a.seed).shuffle(order)
gs = f'{ovl}/stages/SU-{a.group}/stage'; os.makedirs(f'{gs}/img')
steps, lines = [], []
for p in order:
    procs, args = info[p]
    shutil.copy2(f'{a.images}/{p}.K0.dom', f'{gs}/img/{p}.K0.dom'); os.chmod(f'{gs}/img/{p}.K0.dom', 0o755)
    for proc in range(procs):
        n = len(steps); steps.append((n, p, 'B5TL1', proc, 0, args))
        lines.append(f'echo "@@PERF-BEGIN {n} {p} B5TL1 {proc} K0"; ./{p}.K0.dom {args} 2>/tmp/su-perf.err; rc=$?; '
                     f'echo "@@PERF-END {n} {p} B5TL1 {proc} K0 rc=$rc stderr_lines=$(wc -l </tmp/su-perf.err)"; rm -f /tmp/su-perf.err')
open(f'{gs}/run.sh', 'w').write(
    f'# SU-{a.group} (b5b2-suites PREREG): {len(order)} programs, {len(steps)} processes, P1 schedule, seed {a.seed}, one arm (B5TL1).\n'
    'S=$(dirname "$0")\nmkdir -p /tmp/su && { mountpoint -q /tmp/su || mount -t tmpfs tmpfs /tmp/su; } && cd /tmp/su || exit 1\n'
    'cp "$S"/img/*.dom . && chmod 755 *.dom || exit 1\n' + '\n'.join(lines) + f'\necho "@@PERF-{a.group.upper()}-DONE"\n')
bound = int(3 * t_all) + 600
open(f'{ovl}/stages.order', 'w').write(f'/stages/SU-ctrprobe\n/stages/SU-{a.group}\n')
open(f'{ovl}/stages.bound', 'w').write(f'SU-ctrprobe 600\nSU-{a.group} {bound}\n')
with open(f'{a.out}/steps.tsv', 'w') as f:
    f.write('n\tprogram\tarm\tproc\tK\targs\n'); [f.write('\t'.join(map(str, s)) + '\n') for s in steps]
with open(f'{a.out}/images.sha256', 'w') as f:
    for p in sorted(progs): f.write(f'{sha(f"{gs}/img/{p}.K0.dom")}  {p}.K0.dom\n')
print(f'SU-{a.group}: {len(order)} programs ({sum(p in nonre for p in order)} non-reentrant), {len(steps)} processes, '
      f'cost model {t_all / 3600:.2f} h, stage bound {bound} s; overlay {sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(ovl) for f in fs):,} B')
