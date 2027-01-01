#!/usr/bin/env python3
"""patch-print.py IN.bin OUT.bin (runtime lane, 2027-01-02): CF-SC-LFC-gtr's fw_payload.bin with 12 code bytes and one format string of the
kernel's handle_signal changed in place, same size, nothing moved. The kill message of a protected program then prints 64 bytes each of
pt_regs from epc (epc ra sp gp tp t0 t1 t2), from status (status badaddr cause orig_a0 tagged ...) and from a0 (a0-a7), little-endian."""
import struct, sys
d = bytearray(open(sys.argv[1], 'rb').read()); IMG = 0x200000
code = IMG + 0x465c; old = struct.pack('<III', 0x04892683, 0x4b872603, 0x68070593)
assert d[code:code + 12] == old, d[code:code + 12].hex()
addi = lambda rd, rs, imm: (imm & 0xfff) << 20 | rs << 15 | rd << 7 | 0x13
d[code:code + 12] = struct.pack('<III', addi(13, 9, 80), addi(12, 9, 256), addi(11, 9, 0))   # a3, a2, a1 from s1 = regs
o = b'\x016sublet: %s[%d]: signal %d has a handler, caught signals are not supported: killed\n\0'
n = b'\x016sublet: DIAG-REGS %64phN %64phN %64phN signal with a handler: killed\n\0'
assert d.count(o) == 1 and len(n) <= len(o)
i = d.find(o); d[i:i + len(o)] = n + b'\0' * (len(o) - len(n))
open(sys.argv[2], 'wb').write(d)
a = open(sys.argv[1], 'rb').read(); print('bytes changed', sum(x != y for x, y in zip(a, d)), 'size', len(a), len(d))
