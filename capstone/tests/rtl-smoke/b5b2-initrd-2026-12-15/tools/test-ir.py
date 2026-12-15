"""test-ir.py DIR: board-free tests of run_sup_bare-linux6.py and ir-gate.py (DIR holds both and fake2/). Each case runs the
real driver against the fake console (fake2) and checks rc, the log's verdict line, and the fake's command sequence.
Host refusals must touch no console at all (no 'fake' line on stdout). Prints PASS/FAIL per case and a summary; exit 1 on any FAIL."""
import hashlib, os, pathlib, re, subprocess, sys, tempfile
D = pathlib.Path(sys.argv[1]).resolve(); X = '<HDD>/capstone/b5b2linux'
DTS = pathlib.Path('<HDD>/capstone/trapk/fpga-final/caplifive-b5b2-sstc.dts').read_text()
T = pathlib.Path(tempfile.mkdtemp(prefix='irtest-')); fails = 0
def dtb(extra):
    s = DTS.replace('sublet.dom_binfmt=1";', 'sublet.dom_binfmt=1' + extra + '";'); assert DTS.count('sublet.dom_binfmt=1";') == 1
    p = T / 'x.dts'; p.write_text(s); o = T / 'x.dtb'
    subprocess.run(['dtc', '-I', 'dts', '-O', 'dtb', '-o', str(o), str(p)], check=True, capture_output=True); return o.read_bytes()
def fw(name, *dtbs):
    b = os.urandom(70000).replace(b'\xd0\x0d\xfe\xed', b'\x00\x0d\xfe\xed')
    for d in dtbs: b += d + os.urandom(5000).replace(b'\xd0\x0d\xfe\xed', b'\x00\x0d\xfe\xed')
    p = T / name; p.write_bytes(b); return p, hashlib.sha256(b).hexdigest()
ir = T / 'initrd.cpio'; ir.write_bytes(os.urandom(4096)); irsha = hashlib.sha256(ir.read_bytes()).hexdigest()
FW0 = fw('fw0.bin', dtb(''))
FWI = fw('fwi.bin', dtb(' initrdmem=0x98000000,4096'))
FWW = fw('fww.bin', dtb(' initrdmem=0x98000000,4097'))
FWA = fw('fwa.bin', dtb(' initrdmem=0x99000000,4096'))
FW2 = fw('fw2.bin', dtb(' initrdmem=0x98000000,4096'), dtb(''))
log = T / 'uart.log'; log.write_text('boot\nTRAPTEST: up\nTRAPTEST: done\n')
GOOD = f'{ir}:{irsha}:0x98000000'

def run(drv, fwp, initrd=None, **fake):
    out = T / ('out-' + os.urandom(4).hex())
    env = dict(os.environ, FPGA_URL='dry', FPGA_BITSTREAM='seal.bit', LX_IMG=str(fwp[0]), LX_SHA=fwp[1], LX_OUT=str(out),
               LX_DRIVER_RS=str(D / 'fake2'), LX_BOUND='60', LX_SILENCE_S='30', FAKE_LOG=str(log), FAKE_LINES='10',
               FAKE_SWLOG=str(T / 'sw.log'))
    env.pop('LX_INITRD', None)
    if initrd is not None: env['LX_INITRD'] = initrd
    env.update(fake)
    p = subprocess.run([sys.executable, drv], env=env, capture_output=True, text=True, timeout=300)
    rl = (out / 'run.log').read_text() if (out / 'run.log').exists() else ''
    fk = [l for l in p.stdout.splitlines() if l.startswith('fake')]
    return p.returncode, rl, fk

def case(name, cond, detail=''):
    global fails
    print(('PASS ' if cond else 'FAIL ') + name + ('' if cond else ' :: ' + detail[:600])); fails += not cond

L6 = str(D / 'run_sup_bare-linux6.py'); L5 = f'{X}/run_sup_bare-linux5.py'
# 1. no initrd: identical console sequence to linux5's under the same fake
r5, l5, f5 = run(L5, FW0); r6, l6, f6 = run(L6, FW0)
strip = lambda fk: [re.sub(r'lx-[0-9a-f]{12}', 'lx-H', x) for x in fk]
case('no initrd: rc 0 and the same console sequence as linux5', r6 == 0 and r5 == 0 and strip(f5) == strip(f6) and not any('ir-' in x for x in f6),
     f'{r5} {r6}\n{f5}\n{f6}')
# 2. positive
r, l, f = run(L6, FWI, GOOD)
seq = [x for x in f if x.startswith(('fake upload', 'fake gdb monitor load_image', 'fake gdb set $pc', "fake emit gdb_input 'continue"))]
want = [r'fake upload lx-\w+\.bin \d+', rf'fake upload ir-{irsha[:12]}\.bin 4096', r'fake gdb monitor load_image images/lx-\w+\.bin 0x80000000 bin',
        rf'fake gdb monitor load_image images/ir-{irsha[:12]}\.bin 0x98000000 bin timeout=60', r'fake gdb set \$pc = 0x80000000', r"fake emit gdb_input 'continue"]
case('initrd exact: rc 0; upload, firmware load, initrd load at 0x98000000 (timeout 60 + size/100 KiB), then set $pc and continue',
     r == 0 and len(seq) == 6 and all(re.match(w, s) for w, s in zip(want, seq)) and 'initrd load complete' in l and '4096 bytes written at address 0x98000000' in l,
     f'{r}\n{seq}\n{l}')
# 3-8: host refusals, no console touched
for name, fwp, spec, frag in [
    ('wrong sha', FWI, f'{ir}:{"0" * 64}:0x98000000', 'sha256'),
    ('DTB size differs', FWW, GOOD, 'is not exactly'),
    ('DTB address differs', FWA, GOOD, 'is not exactly'),
    ('DTB names initrdmem, no LX_INITRD', FWI, None, 'LX_INITRD is not set'),
    ('missing initrd file', FWI, f'{T}/nope.cpio:{irsha}:0x98000000', 'does not exist'),
    ('two device trees', FW2, GOOD, 'device trees'),
    ('malformed LX_INITRD', FWI, 'just-a-path', 'not <path>'),
]:
    r, l, f = run(L6, fwp, spec)
    case(f'host refusal, {name}: rc 1, HARD STOP, no console use', r == 1 and 'HARD STOP' in l and frag in l and f == [], f'{r} {f}\n{l}')
# 9-12: board-side refusals: no continue, powered off and unlocked
for name, kw, frag in [('short count', {'FAKE_WRITTEN': 'short'}, 'OpenOCD said'), ('wrong address', {'FAKE_WRITTEN': 'wrongaddr'}, 'OpenOCD said'),
                       ('no bytes-written line', {'FAKE_WRITTEN': 'none'}, 'OpenOCD said None'),
                       ('initrd upload fails', {'FAKE_UPLOAD_FAIL': 'ir-'}, 'initrd upload failed')]:
    r, l, f = run(L6, FWI, GOOD, **kw)
    case(f'board refusal, {name}: rc 1, no continue, power off, unlock', r == 1 and frag in l and not any('continue' in x for x in f)
         and 'fake power False' in f and 'fake unlock' in f and not (pathlib.Path(l and '/') and False), f'{r} {f}\n{l}')
# ir-gate.py: the same host checks, as run-one-j.sh calls it
G = str(D / 'ir-gate.py')
for name, fwp, spec, want_rc in [('pass', FWI, GOOD, 0), ('no initrd, none named', FW0, '', 0), ('wrong sha', FWI, f'{ir}:{"0" * 64}:0x98000000', 1),
                                 ('size differs', FWW, GOOD, 1), ('named, not given', FWI, '', 1), ('two trees', FW2, GOOD, 1),
                                 ('missing', FWI, f'{T}/nope:{irsha}:0x98000000', 1), ('given, none named', FW0, GOOD, 1)]:
    p = subprocess.run([sys.executable, '-I', G, str(fwp[0]), spec], capture_output=True, text=True)
    case(f'ir-gate {name}: rc {want_rc}', p.returncode == want_rc and ('PASS' if want_rc == 0 else 'STOP') in p.stdout, f'{p.returncode} {p.stdout}')
print(f'== {fails} FAIL' if fails else '== ALL PASS'); sys.exit(1 if fails else 0)
