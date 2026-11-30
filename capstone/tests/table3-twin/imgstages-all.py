#!/usr/bin/env python3
"""imgstages-all.py IMAGE... (nested lane, 2026-12-01): every stage an Image (or fw_payload.bin) carries in its
built-in initramfs, by parsing the cpio, not by a name pattern. runtime's imgstages.py matches only SPEC-shaped names
(`<letters><digits>-<3 digits>.<name>`), so it cannot see the Table 3 stages (`T1-sqlite`) and reads nothing for them;
this lists every top-level entry under /stages, per cpio segment, plus each segment's /init sha256.
Exit 1 when an image has no gzip cpio blob: "no data" is an error, not an empty list."""
import hashlib, re, sys, zlib

PAT = re.compile(rb'stages/([A-Za-z0-9]+-[0-9]{3}\.[a-z0-9_]+)')  # imgstages.py's own pattern


def segments(b):
    """Split a concatenated newc stream into segments (one per TRAILER!!!); yield [(name, data)]."""
    off, seg = 0, []
    while off + 110 <= len(b):
        if b[off:off + 6] not in (b'070701', b'070702'):
            nz = re.compile(rb'07070[12]').search(b, off)
            if not nz:
                break
            off = nz.start()
            continue
        h = b[off:off + 110]
        namesize, filesize = int(h[94:102], 16), int(h[54:62], 16)
        name = b[off + 110:off + 110 + namesize - 1].decode('latin-1')
        p = (off + 110 + namesize + 3) & ~3
        data = b[p:p + filesize]
        off = (p + filesize + 3) & ~3
        if name == 'TRAILER!!!':
            yield seg
            seg = []
        else:
            seg.append((name, data))
    if seg:
        yield seg


def main():
    rc = 0
    for path in sys.argv[1:]:
        d = open(path, 'rb').read()
        blobs = 0
        for m in re.finditer(rb'\x1f\x8b\x08', d):
            try:
                o = zlib.decompressobj(16 + zlib.MAX_WBITS)
                b = o.decompress(d[m.start():m.start() + 80_000_000])
            except Exception:
                continue
            if b[:6] not in (b'070701', b'070702'):
                continue
            blobs += 1
            for i, seg in enumerate(segments(b)):
                names = [n.lstrip('./') for n, _ in seg]
                st = sorted({n.split('/')[1] for n in names if n.startswith('stages/') and n.count('/') >= 1 and n.split('/')[1]})
                init = [hashlib.sha256(x).hexdigest()[:12] for n, x in seg if n.lstrip('./') == 'init']
                print(f'{path} blob {blobs} segment {i + 1}: {len(seg)} entries, /init {init or "-"}, stages {st}')
                # where imgstages.py's pattern hits: a stage DIRECTORY entry, or text inside a file (a comment)
                for n, x in seg:
                    for h in sorted(set(PAT.findall(n.encode('latin-1')))):
                        print(f'  imgstages.py pattern {h.decode()} in an entry NAME: {n}')
                    for h in sorted(set(PAT.findall(x))):
                        print(f'  imgstages.py pattern {h.decode()} inside the CONTENT of {n}')
        if not blobs:
            print(f'{path}: NO gzip cpio blob found', file=sys.stderr)
            rc = 1
    sys.exit(rc)


main()
