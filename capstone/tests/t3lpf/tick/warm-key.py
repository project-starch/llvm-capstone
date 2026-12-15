# warm-key.py CAPTURE READER OPCOUNT: t3-read.py's own window and program formula, applied to every @@SPEC-END window AND
# the @@T3-WARMUP-END window, summed against the plugin's image region (post hoc check of the KEY-MATCH gap).
import re, sys, types
cap, rdr, oc = sys.argv[1:4]
src = open(rdr).read(); R = types.ModuleType('rd'); exec(compile(src.rstrip()[:-len('main()')], rdr, 'exec'), R.__dict__)
U = 1 << 7; FWF = 251.0; KE = 170.0
log = open(cap, 'rb').read().decode(errors='replace').replace('\r', '')
hd, recs, sha = R.table(log)
f = (hd['cf'] - hd['c0']) / ((hd['tf'] - hd['t0']) / 1e9)
times, c = [hd['t0'] / 1e9], 0
for dc, *_ in recs:
    c += dc; times.append(hd['t0'] / 1e9 + c / f)
prog = lambda r: (r[1] - r[4] - r[8] - r[10]) / U - FWF * r[7] - KE * r[6]
tot = {}
for ln in log.split('\n'):
    m = re.search(r'@@SPEC-END \d+ run (\S+) 0 rc=\d+ up0=([0-9.]+) up1=([0-9.]+)', ln) or re.search(r'@@T3-WARMUP-END (w0) rc=\d+ up0=([0-9.]+) up1=([0-9.]+)', ln)
    if m:
        W = R.window(times, float(m.group(2)), float(m.group(3))); tot[m.group(1)] = sum(prog(r) for r in recs[W[0]:W[-1]])
img = [int(l.split()[2]) for l in open(oc) if l.startswith('ALL image ')][0]
for k, v in tot.items(): print(f'{k} {v:,.0f}')
s = sum(tot.values()); print(f'windows incl. warm-up {s:,.0f} image {img:,} off {100 * (s - img) / img:+.4f} %')
