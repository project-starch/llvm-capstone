"""t3tick-join.py GRADE-a GRADE-b ... (nested lane, 2026-12-18): joins the PHP/CPython half boots of the Table 3 tick sessions.
Reads the CMD lines of t3tick-grade.py outputs (u1 p1 from the -a boot, p2 u2 from the -b boot) and prints one PAIR line per
counter: change = mean(p1, p2) / mean(u1, u2) - 1; repeat spread = |x1 - x2| / mean(x1, x2), as the board reader prints it."""
import re,sys
D={}
for f in sys.argv[1:]:
    for ln in open(f):
        m=re.match(r'CMD (t3-\w+)-[ab] (\w\d) rc=\d+ run ([0-9.]+) s .* outside-kernel ([0-9,]+) program ([0-9,]+)',ln)
        if m: D.setdefault(m[1],{})[m[2]]=(float(m[3]),float(m[4].replace(',','')),float(m[5].replace(',','')))
for w,a in D.items():
    for i,name in ((1,'cycles outside the kernel'),(2,'program instructions'),(0,'run time')):
        s=(a['u1'][i]+a['u2'][i])/2; p=(a['p1'][i]+a['p2'][i])/2
        sp=lambda x,y:100*abs(x-y)/((x+y)/2)
        print(f'PAIR {w} {name} (halves joined: u1 p1 from -a, p2 u2 from -b): stock {s:,.2f} protected {p:,.2f} change {100*(p/s-1):+.3f} % (repeat spread stock {sp(a["u1"][i],a["u2"][i]):.3f} %, protected {sp(a["p1"][i],a["p2"][i]):.3f} %)')
