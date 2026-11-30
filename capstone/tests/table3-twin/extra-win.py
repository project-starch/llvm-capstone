# extra-win.py CAPTURE READER SHIFT u0:u1 [u0:u1 ...]: program instructions (t3-read.py's formula) in arbitrary windows
import sys, types
src = open(sys.argv[2]).read(); R = types.ModuleType('rd'); exec(compile(src.rstrip()[:-len('main()')], sys.argv[2], 'exec'), R.__dict__)
U = 1 << int(sys.argv[3]); log = open(sys.argv[1], 'rb').read().decode(errors='replace').replace('\r', '')
hd, recs, sha = R.table(log); f = (hd['cf'] - hd['c0']) / ((hd['tf'] - hd['t0']) / 1e9)
times, c = [hd['t0'] / 1e9], 0
for dc, *_ in recs:
    c += dc; times.append(hd['t0'] / 1e9 + c / f)
prog = lambda r: (r[1] - r[4] - r[8] - r[10]) / U - 251.0 * r[7] - 170.0 * r[6]
print('first/last interrupt time', round(times[0], 2), round(times[-1], 2))
for w in sys.argv[4:]:
    u0, u1 = map(float, w.split(':')); W = R.window(times, u0, u1); wr = recs[W[0]:W[-1]]
    print(f'WIN {u0}:{u1} ticks {len(wr)} program {sum(prog(r) for r in wr):,.0f}')
