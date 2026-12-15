"""ir-gate.py FW_PAYLOAD [LX_INITRD-value]: the external-initrd host gate, before any board use (board lane, 2026-12-15).
With an LX_INITRD value (<path>:<sha256>:<addr>): the file's sha256 must equal <sha256>, and FW_PAYLOAD must hold exactly one
device tree whose bootargs carry exactly one initrdmem=<addr>,<size> equal to this file's address and byte size.
Without one: FW_PAYLOAD's device tree must name no initrdmem (a payload that expects an initrd never boots without it).
Prints one line. Exit 0 PASS, 1 STOP. The same checks run again inside run_sup_bare-linux6.py."""
import hashlib, pathlib, re, struct, sys

def trees(d):
    out = []; i = d.find(b'\xd0\x0d\xfe\xed')
    while i >= 0:
        sz = struct.unpack('>I', d[i+4:i+8])[0]
        if 0x400 < sz < 0x100000:
            out.append(d[i:i+sz])
        i = d.find(b'\xd0\x0d\xfe\xed', i + 4)
    return out

def main():
    fw = pathlib.Path(sys.argv[1]).read_bytes(); spec = sys.argv[2] if len(sys.argv) > 2 else ''
    t = trees(fw)
    if len(t) != 1:
        print(f'IR-GATE STOP: {len(t)} device trees in {sys.argv[1]}, not exactly one'); return 1
    im = [(int(a, 0), int(b, 0)) for a, b in re.findall(rb'initrdmem=(0x[0-9a-fA-F]+|[0-9]+),(0x[0-9a-fA-F]+|[0-9]+)', t[0])]
    if not spec:
        if im:
            print(f'IR-GATE STOP: the DTB names initrdmem={im[0][0]:#x},{im[0][1]} but no initrd is given'); return 1
        print('IR-GATE PASS: no initrd, and the DTB names none'); return 0
    parts = spec.rsplit(':', 2)
    if len(parts) != 3:
        print(f'IR-GATE STOP: not <path>:<sha256>:<addr>: {spec!r}'); return 1
    p, want, a = pathlib.Path(parts[0]), parts[1], int(parts[2], 0)
    if not p.is_file():
        print(f'IR-GATE STOP: initrd {p} does not exist'); return 1
    b = p.read_bytes(); h = hashlib.sha256(b).hexdigest()
    if h != want:
        print(f'IR-GATE STOP: initrd {p.name} sha256 {h[:16]} is not {want[:16]}'); return 1
    if im != [(a, len(b))]:
        print(f'IR-GATE STOP: the DTB initrdmem {[(hex(x), y) for x, y in im]} is not exactly [({a:#x}, {len(b)})]'); return 1
    print(f'IR-GATE PASS: initrd {p.name} sha256 {h[:16]}, {len(b)} B at {a:#x}, equal to the DTB initrdmem'); return 0

sys.exit(main())
