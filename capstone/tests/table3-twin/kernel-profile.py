#!/usr/bin/env python3
"""kernel-profile.py CAPTURE STAGE-REGEX (nested lane, 2026-12-01): per command of a Table 3 board capture, the kernel's
share from the tick table (record fields 3 = kernel cycles, 6 = kernel entries from U, 9 = other traps), over the same
window t3-read-board.py uses, plus kernel seconds per 1-s bin (100 ticks) from the command's start. Asked by the
runtime lane: where SQLite's stock u1 spends its extra kernel time. T3DIR names the readers' directory."""
import os, re, sys
T=os.environ.get('T3DIR', os.path.dirname(os.path.abspath(__file__)))  # holds read-ticklog.py and t3-read-board.py
import types
R=types.ModuleType('rd'); _s=open(T+'/read-ticklog.py').read(); exec(compile(_s.rstrip()[:-len('main()')],'rt','exec'),R.__dict__)
cap=sys.argv[1]; stage_re=sys.argv[2]
log=open(cap,'rb').read().decode(errors='replace').replace('\r','')
# clean splices as the board reader does
src=open(T+'/t3-read-board.py').read()
ns={}; ns.update(re=re,R=R); exec(src[src.index('FOREIGN'):src.index('def graded')],ns)
raw=log; log=ns['clean'](raw)
hd,recs,sha=R.table(raw)
f=(hd['cf']-hd['c0'])/((hd['tf']-hd['t0'])/1e9)
times=[hd['t0']/1e9]; c=0
for r in recs: c+=r[0]; times.append(hd['t0']/1e9+c/f)
S=ns['stages'](log)
for st,d in S.items():
    if not re.search(stage_re,st): continue
    for arm,(i,rc,u0,u1) in sorted(d['cmds'].items(), key=lambda x:x[1][0]):
        W=R.window(times,u0,u1); wr=recs[W[0]:W[-1]]
        cyc=sum(x[0] for x in wr); kc=sum(x[3] for x in wr); ke=sum(x[6] for x in wr); oth=sum(x[9] for x in wr)
        # kernel cycles by 1-s bins from the start
        n=len(wr); first=sum(x[3] for x in wr[:200]); rest=kc-first
        sec=[sum(x[3] for x in wr[k:k+100])/25e6 for k in range(0,n,100)]
        print(f'{st} {arm} up0 {u0:.2f} run {u1-u0:.2f} ticks {n} kernel {kc/25e6:.2f}s entries {ke:,} kcyc/entry {kc/max(ke,1):,.0f} other-traps {oth:,} | first2s kernel {first/25e6:.2f}s rest {rest/25e6:.2f}s')
        print('   kernel s per 1-s bin:', ' '.join(f'{x:.2f}' for x in sec))
