#!/usr/bin/env python3
"""make-corpus-ovl.py OUT SPEC... (nested lane, 2026-11-25): an overlay for compiler's B5b-2 /init (trapk/fpga/boot5:
/init, smoke.dom unchanged, /probes.list empty) that runs bug-corpus images on the trap route. Each SPEC is
STAGE:LABEL:DIR:NAMES, NAMES a comma list of image stems in DIR (DIR/<stem>.dom) with an optional '=ARGS' suffix per
stem (default: the stem's tag from DIR/build.json, else no argument). All images of a stage go in ONE solid xz tar
(they share most bytes, so the tar costs a fraction of their sum). The stage's run.sh unpacks it into /tmp/nt/img,
then per image, in the order given:
  @@CASE-BEGIN LABEL STEM
  (fresh /tmp/nt/r as the starting directory) CAPSTONE_EXEC_DIAGNOSTICS=1 ./capstone-vexec /tmp/nt/img/STEM.dom ARGS
      under setsid, stdin /dev/null, stdout and stderr to the console, killed with its process group after PER s
      (env PER, default 300), which prints @@CASE-TIMEOUT LABEL STEM
  @@CASE-END LABEL STEM rc=N
capstone-vexec is trap/eval's runtime/virtual/trap-vexec.sh (b5b2/wt-trap), copied unchanged. Refuses an existing OUT."""
import json, os, shutil, subprocess, sys, tarfile, io
from pathlib import Path
BOOT5 = Path('<hdd>/capstone/trapk/fpga/boot5/ovl')
VEXEC = Path('<hdd>/capstone/nested/b5b2/wt-trap/capstone/runtime/virtual/trap-vexec.sh')
out = Path(sys.argv[1]); specs = sys.argv[2:]
assert specs and not out.exists(), out
per = int(os.environ.get('PER', '300'))
out.mkdir(parents=True)
for f in ('init', 'smoke.dom'):
    shutil.copy2(BOOT5 / f, out / f)
(out / 'probes.list').write_text('')
for spec in specs:
    stage, label, d, names = spec.split(':', 3)
    d = Path(d); st = out / 'stages' / stage / 'stage'; st.mkdir(parents=True)
    shutil.copy2(VEXEC, st / 'capstone-vexec'); (st / 'capstone-vexec').chmod(0o755)
    bj = json.loads((d / 'build.json').read_text()) if (d / 'build.json').is_file() else {}
    items = []
    for n in names.split(','):
        stem, _, args = n.partition('=')
        if not args:
            args = (bj.get('cases', {}).get(stem, {}) or {}).get('tag') or ''
        assert (d / f'{stem}.dom').is_file(), d / f'{stem}.dom'
        items.append((stem, args))
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode='w', format=tarfile.USTAR_FORMAT) as t:
        for stem, _ in items:
            ti = t.gettarinfo(str(d / f'{stem}.dom'), arcname=f'{stem}.dom'); ti.uid = ti.gid = 0; ti.uname = ti.gname = ''
            ti.mtime = 0; ti.mode = 0o755
            with open(d / f'{stem}.dom', 'rb') as f:
                t.addfile(ti, f)
    xz = subprocess.run(['xz', '-9e', '--format=xz', '--check=crc32', '--lzma2=preset=9e,dict=64MiB', '-c'],
                        input=raw.getvalue(), capture_output=True, check=True).stdout
    (st / 'img.tar.xz').write_bytes(xz)
    L = ['#!/bin/sh', f'# bug-corpus images on the trap route, {label} (nested lane, make-corpus-ovl.py)',
         'S=$(cd "$(dirname "$0")" && pwd)',
         'mkdir -p /tmp/nt && { mountpoint -q /tmp/nt || mount -t tmpfs tmpfs /tmp/nt; } || exit 1',
         'rm -rf /tmp/nt/img && mkdir -p /tmp/nt/img && xzcat "$S/img.tar.xz" | tar -x -C /tmp/nt/img || exit 1',
         'cp "$S/capstone-vexec" /tmp/nt/capstone-vexec && chmod 755 /tmp/nt/capstone-vexec || exit 1',
         f'echo "@@CORPUS-STAGE {label} images={len(items)} per={per}"']
    for stem, args in items:
        L += [f'echo "@@CASE-BEGIN {label} {stem}"',
              'cd / && rm -rf /tmp/nt/r && mkdir -p /tmp/nt/r && cd /tmp/nt/r || exit 1',
              f'CAPSTONE_EXEC_DIAGNOSTICS=1 setsid /tmp/nt/capstone-vexec /tmp/nt/img/{stem}.dom {args} < /dev/null 2>&1 & p=$!',
              f'( sleep {per}; kill -9 -$p 2>/dev/null && echo "@@CASE-TIMEOUT {label} {stem}" ) & w=$!',
              'wait $p; rc=$?; kill $w 2>/dev/null; wait $w 2>/dev/null',
              f'echo "@@CASE-END {label} {stem} rc=$rc"']
    L += ['cd / && rm -rf /tmp/nt/r /tmp/nt/img', f'echo "@@CORPUS-DONE {label}"', '']
    (st / 'run.sh').write_text('\n'.join(L)); (st / 'run.sh').chmod(0o755)
    tot = sum((d / f'{s}.dom').stat().st_size for s, _ in items)
    print(f'{stage} {label}: {len(items)} images, {tot:,} B, tar.xz {len(xz):,} B')
