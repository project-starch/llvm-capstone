#!/usr/bin/env python3
"""sbi-hpm-apply.py SBI_TREE: the Full Sstc HPM probe's firmware change, on a clone of sbi-keep 25b14da6 (runtime lane,
2026-12-02). Derived from the tick log's sbi-tick-apply.py part 1. On the cold boot path, after sbi_pmu_init:
mhpmevent3..8 = 24, 25, 26, 27, 28, 2 (eb0eed044 perf_counters.sv: tag read issued, marked-page load freed by the TWC,
tag write issued, page fill started, cycles in a tag phase, L1D miss), mcountinhibit[3..8] cleared, and scounteren[3..8]
set so U-mode may read hpmcounter3..8 (stock writes 7 in mstatus_init; the board kernel never writes scounteren).
Every write goes through csr_*_allowed; one console line reads everything back:
"HPMFW ev=a,b,c,d,e,f inh=0x... scen=0x... trap=n". Refused if already applied."""
import sys
root = sys.argv[1]
# optional second argument (Amendment 6): six comma-separated event codes; default pass A
EV = sys.argv[2] if len(sys.argv) > 2 else '24,25,26,27,28,2'
assert len(EV.split(',')) == 6 and all(x.isdigit() for x in EV.split(','))
f = f'{root}/lib/sbi/sbi_init.c'
t = open(f).read()
if 'HPMFW' in t:
    sys.exit('sbi-hpm-apply: already applied')
INC = '#include <sbi/sbi_version.h>\n'
FN = r'''
#include <sbi/sbi_csr_detect.h>
/* Full Sstc HPM probe (runtime lane, 2026-12-02): hpmcounter3..8 count TWC events 24-28 and L1D misses, U may read */
static void hpm_probe_init(void)
{
	static const unsigned long evs[6] = {@EVS@};
	struct sbi_trap_info t = {0};
	unsigned long r[6] = {0}, inh = 0, scen = 0, ntrap = 0;
	int i;

	for (i = 0; i < 6; i++) {
		t.cause = 0;
		csr_write_num(CSR_MHPMEVENT3 + i, evs[i]);
	}
	t.cause = 0;
	inh = csr_read_allowed(CSR_MCOUNTINHIBIT, (ulong)&t);
	if (!t.cause)
		csr_write_allowed(CSR_MCOUNTINHIBIT, (ulong)&t, inh & ~(0x3fUL << 3));
	ntrap += t.cause ? 1 : 0;
	t.cause = 0;
	scen = csr_read_allowed(CSR_SCOUNTEREN, (ulong)&t);
	if (!t.cause)
		csr_write_allowed(CSR_SCOUNTEREN, (ulong)&t, scen | (0x3fUL << 3));
	ntrap += t.cause ? 1 : 0;
	for (i = 0; i < 6; i++)
		r[i] = csr_read_num(CSR_MHPMEVENT3 + i);
	inh = csr_read(CSR_MCOUNTINHIBIT);
	scen = csr_read(CSR_SCOUNTEREN);
	sbi_printf("HPMFW ev=%lu,%lu,%lu,%lu,%lu,%lu inh=0x%lx scen=0x%lx trap=%lu\n",
		   r[0], r[1], r[2], r[3], r[4], r[5], inh, scen, ntrap);
}
'''
FN = FN.replace('@EVS@', EV.replace(',', ', '))
OLD = '''	rc = sbi_pmu_init(scratch, true);
	if (rc) {
		sbi_printf("%s: pmu init failed (error %d)\\n",
			   __func__, rc);
		sbi_hart_hang();
	}
'''
for old, new in ((INC, INC + FN), (OLD, OLD + '\thpm_probe_init();\n')):
    n = t.count(old)
    if n != 1:
        sys.exit(f'sbi-hpm-apply: {n} matches for {old[:40]!r}')
    t = t.replace(old, new)
open(f, 'w').write(t)
print('sbi-hpm-apply: applied to', f)
