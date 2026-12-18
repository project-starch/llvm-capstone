#!/usr/bin/env python3
"""make-t3-lpf.py (nested lane, 2026-12-14): make-t3.py v11 for Table 3 on the Optimized footing (LPFA). Two changes:
every image is read from nested/t3lpf (the LPF SDK and flags; strip/, mcdrv/, cpython/) instead of nested/b5b2, and
there is no ZZ-TICK-dump stage, because the Optimized kernel (trapk/fpga-final) has no tick log; run time is read from
the @@SPEC-END windows. Inputs, argv, checks and the v11 warm-up (T3_WARMUP=1) are make-t3.py's.
v12 (2026-12-19) adds the app perlmk (the lpf-ports sv-heads LPF natives on makerand); every other app is unchanged.
Its docstring follows.
make-t3.py OUT APP[,APP...] (nested lane, 2026-11-30): the overlay of a Table 3 boot on the tick-log kernel
(nested/b5b2/tickfinal). Each application is one stage of four commands, u1 p1 p2 u2 (stock, protected nested
allocator, both Full builds), each in a fresh tmpfs directory /tmp/nt/sr with its image xz-unpacked there, printing
@@SPEC-BEGIN/@@SPEC-END with rc and uptime and @@B5-OUT with its output's sha256 (make-boardA.py's form). The last stage,
ZZ-TICK-dump, is the runtime lane's tick-log dump (dev 39ced56c3da2, ovl-extra/TICK-dump/run.sh, copied unchanged), so
each command's window is cut offline from the one table by its up0/up1. /init and /smoke.dom are the ones the
caller passes in (the twin's init-twin, or the board's), and /probes.list is empty. Refuses an existing OUT.
APPs: sqlite (speedtest1 --size 1, the paper's), mruby (bm_ao_render.rb 16), cpython (the paper's seven pyperformance
1.14.0 bodies, json_dumps json_loads pickle richards deltablue regex_v8 nbody, one process each, under the lane's
pyperf stand-in nested/cpy/pyperf-run with CPY_LOOPS=1, each printing a CHECK digest; one command runs all seven via
in/cpy7.sh; the stdlib tree (b5b2/cpython/stage-trap/cpy) and the driver are unpacked once per stage into /tmp/ap,
outside every command's window, PYTHONDONTWRITEBYTECODE=1 so no command leaves bytecode for the next), memcached (the
lane's in-process mc-crusher driver, b5b2/mcdrv, at -m 128, the row's reading; its STREAM/CHECK/MCDRV-END lines echoed), php (the lane's P1 pairing, one image b5b2/build-php.sh, modes 4 and 6 by
PHP_CAP_MODE, `-n bench10-check.php`; st.norm is st.out with the timing column stripped, the lane's normalisation widened to a thousands separator;
php-a runs its u1 p1 and php-b its p2 u2, two boots, because the four commands (~10,500 s) exceed the tick log's
2^20 records at ~100 a second); ffmpeg (the lane's FFmpeg 9.0.1 matroska->mpeg4 decode of the 300-frame
320x180 clip, b5b2/ffmpeg/build-ffmpeg-t3.sh from image set w4's trees, rc 5 = every frame decoded; st.frames is the
framemd5 hash column, whose sha256 for stock-10s.framemd5 is 06865ce60d0da2f2); postgres (the lane's PostgreSQL 17.5
single-user pgbench-derived w2-main, b5b2/pg/build-pg-t3.sh with image set 10's settings, the native ABBA stage pg/stages/a1's
in.tar.xz (cluster fix2, share, w.sql) unpacked per command before its window and the image moved to pg/bin/postgres,
the same postgres --single command line and w.sql on stdin; st.chk is that stage's CHECK/ROWS extract, and the native
reference is work/nref4-main/ref.txt: 4 CHECK lines, ROWS 2000); perl (v10, 2026-12-01: the
Full + ports pair, b5b2/ports/exes perl-stock against perl-full, on SPEC's test makerand.pl with runcpu's own command
line `-I. -I./lib makerand.pl`; st.out is makerand.out, whose SPEC reference is data/test/output/makerand.out).
v11 (2026-12-01): T3_WARMUP=1 adds, in every stage, one discarded run of u1's command before u1 (@@T3-WARMUP-* lines,
which no reader counts); without it the output is v10's, byte for byte."""
import hashlib, io, lzma, os, shutil, subprocess, sys, tarfile
from pathlib import Path
B5 = Path('<hdd>/capstone/nested/b5b2')
IMG = Path('<hdd>/capstone/nested/t3lpf')
CPY = IMG / 'cpython'; PYR = Path('<hdd>/capstone/nested/cpy/pyperf-run')
PGIN = Path('<hdd>/capstone/nested/pg/stages/a1/stage/in.tar.xz')
PGPREP = ('xz -dc in.tar.xz | tar -C /tmp/nt/sr -xf - && rm in.tar.xz && mkdir -p pg/bin && mv {img} pg/bin/postgres '
          '&& chmod 700 pg/cluster || exit 1')
PGARGS = ('--single -D /tmp/nt/sr/pg/cluster -c shared_buffers=4MB -c max_connections=10 -c timezone=GMT -c log_timezone=GMT '
          '-c dynamic_shared_memory_type=sysv -c exit_on_error=true -c fsync=off -c log_startup_progress_interval=0 postgres')
FFIN = Path('<hdd>/capstone/nested/ffmpeg/work/input-10s.mkv')
PHPIN = Path('<hdd>/capstone/nested/appd/php10s/stage/in/bench10-check.php')
PLX = Path('<hdd>/capstone/nested/b5b2/ports/exes')
PLF = Path('<hdd>/capstone/nested/lpfports/exes')  # v12: the lpf-ports LPF natives (app perlmk)
PLMK = Path('<hdd>/capstone/trapk/fpga/spec/SP-B5TL1-g4mk/ovl/stages/B5TL1-500.perlbench_r/stage/in/makerand.pl')
MRB = Path('<hdd>/capstone/nested/oneop/fig10/mruby/prot/source/src/mruby/benchmark/bm_ao_render.rb')
WT = '<hdd>/capstone/wt-nested'
DUMP = 'capstone/tests/rtl-smoke/b5b2-ticklog-2026-11-27/ovl-extra/TICK-dump/run.sh'
out, apps, init, smoke = Path(sys.argv[1]), sys.argv[2].split(','), Path(sys.argv[3]), Path(sys.argv[4])
assert not out.exists(), out
HEAD = '''#!/bin/sh
# {title} (nested lane, make-t3.py): Table 3 on the trap route; each command in a fresh /tmp/nt/sr, the image unpacked there.
S=$(cd "$(dirname "$0")" && pwd)
mkdir -p /tmp/nt && {{ mountpoint -q /tmp/nt || mount -t tmpfs tmpfs /tmp/nt; }} || exit 1
up() {{ cut -d' ' -f1 /proc/uptime; }}
echo "@@SPEC-STAGE {title} arms={arms} commands={n} validations=0"
'''


def cmd(i, name, img, argv, outfile, oracle=False, wrap=None, show=None, pre='', prep=None, exe=None, stdin='/dev/null'):
    L = [f'echo "@@SPEC-ARM-BEGIN {name}"',
         f'cd / && rm -rf /tmp/nt/sr && mkdir -p /tmp/nt/sr && cp -a "$S/in/." /tmp/nt/sr/ && xzcat "$S/bin/{img}.xz" > /tmp/nt/sr/{img} && chmod 755 /tmp/nt/sr/{img} && cd /tmp/nt/sr || exit 1',
         *([prep.format(img=img)] if prep else []),
         f'echo "@@SPEC-BEGIN {i} run {name} 0"', 'u0=$(up)',
         (f'sh ./{wrap} ./{img} > st.out 2> st.err < /dev/null' if wrap else f'{pre}{exe or "./" + img} {argv} > st.out 2> st.err < {stdin}'), 'rc=$?', 'u1=$(up)',
         f'echo "@@SPEC-END {i} run {name} 0 rc=$rc up0=$u0 up1=$u1"']
    if wrap or show:
        L.append('grep -a -E "' + (show or '^(CHECK|FAIL) ') + '" st.out | sed "s/^/@@B5-CHECK ' + name + ' /"')
    if oracle:
        L.append('grep -a "STUDY-ORACLE" st.out | sed "s/^/@@B5-ORACLE ' + name + ' /"')
    if outfile == 'st.norm':
        # [0-9,]: number_format prints a thousands separator, and on the twin the Total line reads 2,615.818 (twin-phpd3);
        # the native reference (Total under 1000 s) normalises to 8f692e64 under either pattern.
        L.append("sed -E 's/ +[0-9][0-9,]*\\.[0-9]{3}$//' st.out > st.norm")
    if outfile == 'st.chk':
        L.append(r'''grep -E 'CHECK|= "|ERROR|FATAL' st.out | grep -E -v 'abalance = ' > st.chk; echo "ROWS $(grep -c 'abalance = ' st.out)" >> st.chk''')
        L.append('sed "s/^/@@B5-CHECK ' + name + ' /" st.chk')
    if outfile == 'st.frames':
        L.append("grep -a -E '^ *0,' st.out | awk -F, '{gsub(/ /,\"\",$NF); print $NF}' > st.frames")
    L += [f'echo "@@B5-OUT {name} sha256=$(sha256sum {outfile} | cut -c1-64) bytes=$(wc -c < {outfile})"',
          f'echo "@@B5-ERR {name} bytes=$(wc -c < st.err)"; head -c 2000 st.err | sed "s/^/@@B5-ERRTEXT {name} /"',
          f'echo "@@SPEC-ARM-END {name}"']
    return L


def stage(d, title, images, files, cmds, setup=None):
    st = d / 'stage'; (st / 'bin').mkdir(parents=True); (st / 'in').mkdir()
    for n, p in images.items():
        (st / 'bin' / f'{n}.xz').write_bytes(lzma.compress(Path(p).read_bytes(), preset=6))
    for n, p in files.items():
        shutil.copy2(p, st / 'in' / n)
    (st / 'in' / 'NO-INPUTS').write_text('')
    L = [HEAD.format(title=title, arms=','.join(c[0] for c in cmds), n=len(cmds))]
    if setup:
        (st / 'tree.tar.xz').write_bytes(setup)
        L += ['cd / && rm -rf /tmp/ap && mkdir -p /tmp/ap && xzcat "$S/tree.tar.xz" | tar -x -C /tmp/ap || exit 1']
    if os.environ.get('T3_WARMUP') == '1':
        # v11 (2026-12-01): one discarded run of the stage's first command (u1, the stock image, its argv, prep and
        # stdin) before u1, in its own fresh /tmp/nt/sr. Its markers are renamed so that no reader counts it: no
        # @@SPEC-BEGIN/@@SPEC-END, no @@B5-* or @@SPEC-ARM-* line; it prints @@T3-WARMUP-END with rc, up0 and up1.
        W = '\n'.join(cmd(0, 'w0', *cmds[0][1:]))
        for a, b in (('@@SPEC-BEGIN 0 run w0 0', '@@T3-WARMUP-BEGIN w0'), ('@@SPEC-END 0 run w0 0', '@@T3-WARMUP-END w0'),
                     ('@@SPEC-ARM-BEGIN w0', '@@T3-WARMUP-ARM w0'), ('@@SPEC-ARM-END w0', '@@T3-WARMUP-ARM-END w0'),
                     ('@@B5-', '@@T3W-')):
            assert a in W, a
            W = W.replace(a, b)
        assert '@@SPEC-' not in W and '@@B5-' not in W
        L += W.split('\n')
    for i, c in enumerate(cmds):
        L += cmd(i, *c)
    L += ['cd / && rm -rf /tmp/nt/sr' + (' /tmp/ap' if setup else ''), f'echo "@@SPEC-DONE {title}"', '']
    (st / 'run.sh').write_text('\n'.join(L)); (st / 'run.sh').chmod(0o755)
    return {n: hashlib.sha256(Path(p).read_bytes()).hexdigest() for n, p in images.items()}


def pair(stock, prot, argv, outfile, oracle=False, wrap=None, show=None, pre=('', ''), prep=None, exe=None, stdin='/dev/null'):
    return [(n, im, argv, outfile, oracle, wrap, show, pr, prep, exe, stdin) for n, im, pr in (('u1', stock, pre[0]), ('p1', prot, pre[1]), ('p2', prot, pre[1]), ('u2', stock, pre[0]))]


CPY7 = '''#!/bin/sh
# cpy7.sh IMAGE (make-t3.py): the paper's seven pyperformance bodies, one process each, in the order the lane's
# CPython rows ran them; a CHECK line each on stdout; exit 1 if any body failed.
rc=0
for b in bm_json_dumps bm_json_loads bm_pickle:pickle bm_richards bm_deltablue bm_regex_v8 bm_nbody; do
  a=; case $b in *:*) a=${b#*:}; b=${b%%:*};; esac
  env PYTHONHOME=/tmp/ap/cpy PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 CPY_LOOPS=1 HOME=/tmp TMPDIR=/tmp "$1" -S /tmp/ap/pr/run.py $b $a || { echo "FAIL $b rc=$?"; rc=1; }
done
exit $rc
'''


def cpy_tree():
    # v9 (2026-12-01): T3_CPY_KEEP=<file> keeps only the listed cpy/ paths (and the directories above them), so the
    # board payload fits its 26,000,000-byte cap (the whole stdlib is 11 MB of xz). Unset, the tree is v8's byte for
    # byte (ovl-cpy2). The list (cpy-keep.txt): cpymem's import-traced tree, the seven bodies' imports on the host
    # (-X importtime) and the modules an error report needs.
    keep, dirs = None, set()
    if os.environ.get('T3_CPY_KEEP'):
        keep = set(Path(os.environ['T3_CPY_KEEP']).read_text().split())
        dirs = {str(Path(k).parent) for k in keep}
        while True:
            more = {str(Path(d).parent) for d in dirs} - dirs - {'.'}
            if not more: break
            dirs |= more
    raw = io.BytesIO()
    def flt(ti):
        if '__pycache__' in ti.name.split('/') and ti.name.startswith('pr'): return None
        if keep is not None and ti.name.startswith('cpy/') and ti.name not in keep and not (ti.isdir() and ti.name in dirs):
            return None
        ti.uid = ti.gid = 0; ti.uname = ti.gname = ''; ti.mtime = 0; return ti
    with tarfile.open(fileobj=raw, mode='w', format=tarfile.USTAR_FORMAT) as t:
        t.add(str(B5 / 'cpython' / 'stage-trap' / 'cpy'), arcname='cpy', filter=flt); t.add(str(PYR), arcname='pr', filter=flt)
    return subprocess.run(['xz', '-9e', '--check=crc32', '-c'], input=raw.getvalue(), capture_output=True, check=True).stdout


out.mkdir(parents=True)
shutil.copy2(init, out / 'init'); shutil.copy2(smoke, out / 'smoke.dom'); (out / 'probes.list').write_text('')
S = out / 'stages'; S.mkdir()
h = {}
for k, app in enumerate(apps):
    if app == 'sqlite':
        h.update(stage(S / f'T{k + 1}-sqlite', 't3-sqlite', {'sq_u': IMG / 'strip/sqlite-unprot.dom', 'sq_p': IMG / 'strip/sqlite-prot.dom'},
                       {}, pair('sq_u', 'sq_p', '--heap 8388608 64 --size 1 st.db', 'st.out', True)))
    elif app == 'mruby':
        h.update(stage(S / f'T{k + 1}-mruby', 't3-mruby', {'mrb_u': IMG / 'strip/mruby-stock.dom', 'mrb_p': IMG / 'strip/mruby-prot.dom'},
                       {'bm_ao_render.rb': MRB}, pair('mrb_u', 'mrb_p', 'bm_ao_render.rb 16', 'st.out')))
    elif app == 'memcached':
        h.update(stage(S / f'T{k + 1}-memcached', 't3-memcached', {'mc_u': IMG / 'mcdrv/stock/mcdrv.strip.dom', 'mc_p': IMG / 'mcdrv/prot/mcdrv.strip.dom'},
                       {}, pair('mc_u', 'mc_p', '128', 'st.out', show='^(MCDRV-M|STREAM|CHECK|MCDRV-END|ERROR)')))
    elif app in ('php', 'php-a', 'php-b'):
        P = pair('php', 'php', '-n bench10-check.php', 'st.norm', pre=('env PHP_CAP_MODE=4 ', 'env PHP_CAP_MODE=6 '))
        P = {'php': P, 'php-a': P[:2], 'php-b': P[2:]}[app]
        h.update(stage(S / f'T{k + 1}-{app}', f't3-{app}', {'php': IMG / 'strip/php-nested.dom'}, {'bench10-check.php': PHPIN}, P))
    elif app == 'perl':
        h.update(stage(S / f'T{k + 1}-perl', 't3-perl', {'pl_u': PLX / 'perl-stock.strip.dom', 'pl_p': PLX / 'perl-full.strip.dom'},
                       {'makerand.pl': PLMK}, pair('pl_u', 'pl_p', '-I. -I./lib makerand.pl', 'st.out')))
    elif app == 'perlmk':
        # 2026-12-19: Table 3's perl row on the Optimized footing as makerand only (the full test's one command, ~11,100 s on
        # the board, exceeds the tick log's 2^20 records): the lpf-ports sv-heads pair, LPF natives perl-stock
        # (ba409ffa4881319e) against perl-heads (2aeb893af5a2b2b4), on SPEC's test makerand.pl, runcpu's command line.
        h.update(stage(S / f'T{k + 1}-perlmk', 't3-perlmk', {'pl_u': PLF / 'perl-stock.strip.dom', 'pl_p': PLF / 'perl-heads.strip.dom'},
                       {'makerand.pl': PLMK}, pair('pl_u', 'pl_p', '-I. -I./lib makerand.pl', 'st.out')))
    elif app == 'postgres':
        h.update(stage(S / f'T{k + 1}-postgres', 't3-postgres', {'pg_u': IMG / 'strip/postgres-stock.dom', 'pg_p': IMG / 'strip/postgres-prot.dom'},
                       {'in.tar.xz': PGIN}, pair('pg_u', 'pg_p', PGARGS, 'st.chk', prep=PGPREP, exe='/tmp/nt/sr/pg/bin/postgres', stdin='w.sql')))
    elif app == 'ffmpeg':
        h.update(stage(S / f'T{k + 1}-ffmpeg', 't3-ffmpeg', {'ff_u': IMG / 'strip/ffmpeg-stock.dom', 'ff_p': IMG / 'strip/ffmpeg-prot.dom'},
                       {'input.mkv': FFIN}, pair('ff_u', 'ff_p', '', 'st.frames')))
    elif app in ('cpython', 'cpython-a', 'cpython-b'):
        # v9: cpython-a (u1 p1) and cpython-b (p2 u2) split the four commands into two boots, as php-a/php-b do: on the
        # board, at the ticklog boot's program CPI (5.59), the four would take ~1.05 M ticks against the log's 2^20.
        cw = S.parent / 'cpy7.sh.tmp'; cw.write_text(CPY7)
        P = pair('cpy_u', 'cpy_p', '', 'st.out', wrap='cpy7.sh')
        P = {'cpython': P, 'cpython-a': P[:2], 'cpython-b': P[2:]}[app]
        h.update(stage(S / f'T{k + 1}-{app}', f't3-{app}', {'cpy_u': CPY / 'stock/image/cpython.dom', 'cpy_p': CPY / 'prot/image/cpython.dom'},
                       {'cpy7.sh': cw}, P, setup=cpy_tree()))
        cw.unlink()
    else:
        sys.exit(f'unknown app {app}')
for k, v in sorted(h.items()):
    print(k, v[:16])
