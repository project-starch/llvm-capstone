#!/usr/bin/env python3
"""Inflate a board tick-log dump up to a given console line (PREREG-board-pl.md Amendment 6c).
Usage: dump-prefix.py <uart.txt> <first damaged file line>
Decodes the base64 lines from @@TICKLOG-BEGIN up to (not including) that line, inflates them as gzip without the
final CRC check, and prints the bytes out, the header magic and the record count field. Exit 0 if the prefix inflates
without error, 1 if inflating fails, 2 if the block is missing."""
import sys, re, base64, zlib, struct
B64 = re.compile(rb'^[A-Za-z0-9+/=]+$')
def main():
    if len(sys.argv) != 3:
        print(__doc__); return 2
    L = open(sys.argv[1], 'rb').read().split(b'\n'); stop = int(sys.argv[2])
    bs = [i for i, x in enumerate(L) if x.rstrip(b'\r') == b'@@TICKLOG-BEGIN']
    if len(bs) != 1 or stop <= bs[0] + 2:
        print('NO BLOCK'); return 2
    data = b''.join(x.rstrip(b'\r') for x in L[bs[0] + 1:stop - 1] if B64.match(x.rstrip(b'\r')))
    data = data[:len(data) // 4 * 4]
    raw = base64.b64decode(data)
    try:
        out = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw)
    except zlib.error as ex:
        print('INFLATE FAILED: %s after %d base64 chars' % (ex, len(data))); return 1
    if len(out) < 16:
        print('INFLATE GAVE %d bytes' % len(out)); return 1
    print('base64 chars %d, gzip bytes %d, inflated bytes %d, magic %r, record count field %d'
          % (len(data), len(raw), len(out), out[:8], struct.unpack('<Q', out[8:16])[0]))
    return 0
sys.exit(main())
