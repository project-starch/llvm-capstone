"""mk-ir-split.py SRC_OVL OUT REL [BASE_DTS] : the external-initrd split of one overlay (board lane, 2026-12-15).
OUT/ovl     = SRC_OVL (cp -a) with the ONE file REL removed (its directory stays). Every other entry is checked equal: the same
              set of paths, the same type and mode, and the same bytes (or link target).
OUT/initrd.cpio = REL alone, packed as make-payload.sh packs the overlay (cd SRC_OVL; ./REL | cpio -o -H newc -R 0:0), so the
              kernel unpacks it over the built-in initramfs at the same path, root-owned, with its mode and mtime.
OUT/sstc-ir.dts/.dtb = BASE_DTS (default trapk/fpga-final/caplifive-b5b2-sstc.dts) with " initrdmem=0x98000000,<cpio bytes>"
              appended to bootargs; dtc round-trips of base and new differ in that one property only.
OUT/IR.txt  = the line to give run-one-j.sh (LX_INITRD) and the hashes. Exit 0, or 1 on any failed check."""
import filecmp, hashlib, os, pathlib, re, shutil, stat, subprocess, sys
ADDR = 0x98000000
src, out, rel = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]), sys.argv[3].lstrip('./')
dts = pathlib.Path(sys.argv[4] if len(sys.argv) > 4 else '<HDD>/capstone/trapk/fpga-final/caplifive-b5b2-sstc.dts')
def die(m): print('IR-SPLIT FAIL:', m); sys.exit(1)
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
f = src / rel
if not f.is_file() or f.is_symlink(): die(f'{rel} is not a regular file in {src}')
if out.exists(): die(f'{out} exists')
out.mkdir(parents=True); o = out / 'ovl'
subprocess.run(['cp', '-a', str(src), str(o)], check=True)
(o / rel).unlink()
# every other entry equal
def walk(r):
    d = {}
    for root, dirs, files in os.walk(r):
        for n in dirs + files:
            p = pathlib.Path(root, n); d[str(p.relative_to(r))] = p
    return d
A, B = walk(src), walk(o)
if set(A) - set(B) != {rel} or set(B) - set(A): die(f'path sets differ beyond {rel}: {sorted(set(A) ^ set(B))[:5]}')
for k, b in B.items():
    a = A[k]; sa, sb = os.lstat(a), os.lstat(b)
    if stat.S_IFMT(sa.st_mode) != stat.S_IFMT(sb.st_mode) or stat.S_IMODE(sa.st_mode) != stat.S_IMODE(sb.st_mode): die(f'{k}: type/mode differ')
    if stat.S_ISLNK(sa.st_mode):
        if os.readlink(a) != os.readlink(b): die(f'{k}: link differs')
    elif stat.S_ISREG(sa.st_mode) and not filecmp.cmp(a, b, shallow=False): die(f'{k}: bytes differ')
print(f'ovl: {len(B)} entries equal to {src.name}, {rel} removed ({f.stat().st_size} B)')
# the initrd
cp = subprocess.run(['cpio', '-o', '-H', 'newc', '-R', '0:0'], input=('./' + rel + '\n').encode(), cwd=src, capture_output=True)
if cp.returncode: die('cpio: ' + cp.stderr.decode()[-200:])
ir = out / 'initrd.cpio'; ir.write_bytes(cp.stdout)
ls = subprocess.run(['cpio', '-it', '-v'], input=cp.stdout, capture_output=True).stdout.decode().strip().splitlines()
if len(ls) != 1 or not ls[0].endswith(' ' + rel): die(f'initrd listing is not exactly {rel}: {ls}')
xd = out / 'xcheck'; xd.mkdir()
subprocess.run(['cpio', '-id', '--quiet'], input=cp.stdout, cwd=xd, check=True)
if sha(xd / rel) != sha(f): die('the unpacked file differs from the source')
shutil.rmtree(xd)
size = ir.stat().st_size
print(f'initrd.cpio: {size} B, sha256 {sha(ir)[:16]}; holds {ls[0]}')
# the DTB
t = dts.read_text(); m = re.findall(r'bootargs = "([^"]*)";', t)
if len(m) != 1 or 'initrdmem' in m[0]: die(f'{dts}: not exactly one bootargs without initrdmem: {m}')
nt = t.replace(f'bootargs = "{m[0]}";', f'bootargs = "{m[0]} initrdmem={ADDR:#x},{size}";')
(out / 'sstc-ir.dts').write_text(nt)
subprocess.run(['dtc', '-I', 'dts', '-O', 'dtb', '-o', str(out / 'sstc-ir.dtb'), str(out / 'sstc-ir.dts')], check=True, capture_output=True)
def rt(p): return subprocess.run(['dtc', '-I', 'dtb', '-O', 'dts', '-'], input=pathlib.Path(p).read_bytes(), capture_output=True).stdout.decode().splitlines()
base_dtb = out / 'base-rt.dtb'
subprocess.run(['dtc', '-I', 'dts', '-O', 'dtb', '-o', str(base_dtb), str(dts)], check=True, capture_output=True)
ra, rb = rt(base_dtb), rt(out / 'sstc-ir.dtb')
diff = [(x, y) for x, y in zip(ra, rb) if x != y]
if len(ra) != len(rb) or len(diff) != 1 or 'bootargs' not in diff[0][1] or f'initrdmem={ADDR:#x},{size}"' not in diff[0][1]: die(f'DTB round-trip differs beyond bootargs: {diff[:3]}')
base_dtb.unlink()
dh = sha(out / 'sstc-ir.dtb')
print(f'sstc-ir.dtb: sha256 {dh[:16]} ({(out / "sstc-ir.dtb").stat().st_size} B), {diff[0][1].strip()}')
(out / 'IR.txt').write_text(f'LX_INITRD={ir.resolve()}:{sha(ir)}:{ADDR:#x}\nDTB={(out / "sstc-ir.dtb").resolve()} {dh}\n'
                            f'SRC={src} REL={rel} file_sha256={sha(f)} file_bytes={f.stat().st_size} cpio_bytes={size}\n')
print('IR-SPLIT PASS')
