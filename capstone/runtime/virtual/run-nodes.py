#!/usr/bin/env python3
"""Growing node tables, bounded quota failures, reuse, and stale denial."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import memory_mode
import trap_platform

HERE = Path(__file__).resolve().parent
SCRIPT = r'''#!/bin/sh
cd /mnt/vm || exit 1
export CAPSTONE_VM_STATS=1 CAPSTONE_EXEC_DIAGNOSTICS=1
export CAPSTONE_NODE_COUNT=__NODE_COUNT__
insmod capstone_vm.ko node_initial_pages=4 node_batch_pages=16__MODULE_ARGS__ || exit 1
__MODE_ECHO__
for mode in growth stale; do
  ./capstone-vexec node.dom "$mode" > /tmp/node.out 2>&1
  echo NODE_EXIT:$mode:$?
  cat /tmp/node.out
done
./capstone-vexec --stats
rmmod capstone_vm || exit 1
insmod capstone_vm.ko node_initial_pages=4 node_batch_pages=16 node_max_pages=6__MODULE_ARGS__ || exit 1
__MODE_ECHO__
./capstone-vexec node.dom budget > /tmp/node.out 2>&1
echo NODE_EXIT:budget:$?
cat /tmp/node.out
./capstone-vexec node.dom growth > /tmp/node.out 2>&1
echo NODE_EXIT:quota:$?
cat /tmp/node.out
./capstone-vexec --stats
rmmod capstone_vm || exit 1
echo VIRTUAL_STAGED_DONE
'''


# ---- the trap route (--route trap) ----
# The node table's page quotas are kernel parameters (sublet.node_*, module_param in arch/riscv/mm/sublet-table.c,
# read-only after boot), so each set of quotas is one boot: its runs, its kernel words, and the quotas the guest must
# then read back from sublet's parameters. node.dom is node-contract.c's trap contract (a node is a live allocation).
TRAP_SCRIPT = r'''#!/bin/sh
cd /mnt/vm || exit 1
export CAPSTONE_EXEC_DIAGNOSTICS=1
export CAPSTONE_NODE_COUNT=__NODE_COUNT__
__ADMIT__
echo "NODE_PAGES:initial=$(cat __PARAMETERS__/node_initial_pages) batch=$(cat __PARAMETERS__/node_batch_pages) max=$(cat __PARAMETERS__/node_max_pages)"
__RUNS__
./capstone-vexec --stats
__LEAVE__
echo VIRTUAL_STAGED_DONE
'''
TRAP_GROWTH_RUNS = r'''for mode in growth stale; do
  ./capstone-vexec node.dom "$mode" > /tmp/node.out 2>&1
  echo NODE_EXIT:$mode:$?
  cat /tmp/node.out
done'''
TRAP_QUOTA_RUNS = r'''./capstone-vexec node.dom budget > /tmp/node.out 2>&1
echo NODE_EXIT:budget:$?
cat /tmp/node.out
./capstone-vexec node.dom growth > /tmp/node.out 2>&1
echo NODE_EXIT:quota:$?
cat /tmp/node.out'''
TRAP_BOOTS = (('growth', TRAP_GROWTH_RUNS, ('sublet.node_initial_pages=4', 'sublet.node_batch_pages=16'),
               'initial=4 batch=16 max=0'),
              ('quota', TRAP_QUOTA_RUNS, ('sublet.node_initial_pages=4', 'sublet.node_batch_pages=16',
                                          'sublet.node_max_pages=6'), 'initial=4 batch=16 max=6'))
# The table's geometry (arch/riscv/mm/cap_rev_table_abi.h): 16-byte records, 256 to a page.
RECORDS_PER_PAGE = 256


def trap_main(p, a):
    if a.unpinned:
        p.error('--unpinned is a module parameter; the trap route has none')
    trap_platform.check_images(a.images)
    trap_platform.check_adapter(a.adapter)
    trap_platform.require_image(a.application, p)
    a.work.mkdir(parents=True, exist_ok=False)
    inputs = {'qemu': a.qemu, 'application': a.application, 'launcher': a.adapter/'capstone-vexec',
              **{n: a.images/n for n in trap_platform.IMAGE_FILES}}
    hashes = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in inputs.items()}
    kernel = hashes['Image']
    gate_text, logs, completed = '', {}, True
    for name, runs, words, _ in TRAP_BOOTS:
        stage = a.work / ('stage-' + name); stage.mkdir()
        for src, dest in ((inputs['application'], 'node.dom'), (inputs['launcher'], 'capstone-vexec')):
            shutil.copy2(src, stage/dest)
        script = (TRAP_SCRIPT.replace('__NODE_COUNT__', str(a.node_count))
                  .replace('__ADMIT__', trap_platform.admit(kernel, 'NODE_'))
                  .replace('__PARAMETERS__', trap_platform.PARAMETERS)
                  .replace('__RUNS__', runs)
                  .replace('__LEAVE__', trap_platform.leave('NODE_')))
        assert '__' not in script.replace('__capstone', ''), 'a placeholder is left in the guest script'
        (stage/'gate.sh').write_text(script)
        gate_text += script
        guest = a.work / ('guest-' + name)
        run = subprocess.run([os.environ.get('PYTHON', 'python3'), str(HERE/'run-staged.py'), '--route', 'trap',
                              '--qemu', str(a.qemu), '--images', str(a.images), '--stage', str(stage),
                              '--work', str(guest), '--timeout', str(a.timeout)]
                             + [x for word in words for x in ('--kernel-arg', word)])
        completed = completed and run.returncode == 0
        serial = guest/'serial.log'
        logs[name] = serial.read_text(errors='replace').replace('\r', '') if serial.exists() else ''
    log = logs['growth'] + logs['quota']
    stats = {}
    for name in logs:
        found = [json.loads(line) for line in logs[name].splitlines() if line.startswith('{"version":2,')]
        stats[name] = found[0] if len(found) == 1 else None
    nm = Path(os.environ['CAPSTONE_LLVM_BIN']) / 'llvm-nm'
    symbols = {}
    for line in subprocess.check_output([str(nm), '--defined-only', str(a.application)], text=True).splitlines():
        fields = line.split()
        if len(fields) == 3:
            symbols[fields[2]] = int(fields[0], 16)
    headers = subprocess.check_output([str(nm.with_name('llvm-readelf')), '-l', str(a.application)], text=True)
    loads = [int(line.split()[2], 16) for line in headers.splitlines() if line.strip().startswith('LOAD ')]
    # The fault line's code= word is where the kernel mapped the image's lowest load address (mm->start_code), so a
    # fault site lies as far from it as its symbol lies from the lowest load address.
    faults = re.findall(r'^capstone-exec: domain fault cause=(\d+) pc=(0x[0-9a-f]+) .*? code=(0x[0-9a-f]+)-', log, re.M)
    grown, quota = stats.get('growth') or {}, stats.get('quota') or {}
    # One population needs about this many growths from the initial pages (a batch per growth); two populations,
    # twice as many. The second population reuses the records the first released (the table never reclaims a slot: a
    # release puts the record on the free list at its next generation, sublet-table.c), so the growth boot's two runs
    # (growth and stale, each its own table) grow about twice one population's need, and without reuse about four
    # times. The bound sits between the two, three times, since each population also takes mallocng's group records.
    per_population = -(-(a.node_count + 2048 - 4 * RECORDS_PER_PAGE) // (16 * RECORDS_PER_PAGE))
    growths = grown.get('sublet.table_growths', -1)
    checks = {'completed': completed,
              'node_quotas': re.findall(r'^NODE_PAGES:(.*)$', log, re.M) == [quotas for *_, quotas in TRAP_BOOTS],
              'growth': 'NODE_EXIT:growth:0' in log and 'NODE_GROWTH_OK' in log,
              'two_live_populations': (log.count('NODE_LIVE:0:%d' % a.node_count) == 2 and
                                       log.count('NODE_LIVE:1:%d' % a.node_count) == 2),
              'stale': 'NODE_EXIT:stale:139' in log and 'NODE_STALE_ACCESS' in log,
              # the stale access is the growth boot's one fault, at its site
              'stale_site': len(faults) >= 1 and 'cap_node_stale' in symbols and bool(loads) and
                  int(faults[0][1], 16) - int(faults[0][2], 16) == symbols['cap_node_stale'] - min(loads),
              'budget_errno': 'NODE_EXIT:budget:0' in log and 'NODE_BUDGET_OK' in log,
              # growth under the quota: a derivation with no slot raises cause 30, which the kernel cannot answer
              'quota_fault': 'NODE_EXIT:quota:139' in log,
              # a read after free faults with cause 25 on this route (the stale lifetime), the quota with cause 30
              'causes': [f[0] for f in faults] == ['25', '30'],
              'grew_past_initial': growths > 0,
              'reused_released_records': 0 < growths <= 3 * per_population,
              # under node_max_pages=6 a table grows at most once, from its 4 initial pages to 6: two runs, two growths
              'quota_bounded_growth': 0 <= quota.get('sublet.table_growths', -1) <= 2,
              # rmmod's counterpart: after each boot's runs no context, and no table page, is left
              'cleanup': all(st and st.get('sublet.live_contexts') == 0 and st.get('sublet.table_pages') == 0
                             for st in stats.values()) and log.count('NODE_CLEANUP:0\n') == len(TRAP_BOOTS),
              'trap_route_verified': trap_platform.route_verified(log, kernel, len(TRAP_BOOTS)),
              'no_contract_failure': 'NODE_FAIL:' not in log}
    checks['inputs_unchanged'] = hashes == {
        k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in inputs.items()}
    result = {'schema': 1, 'route': 'trap', 'status': 'PASS' if all(checks.values()) else 'FAIL',
              'checks': checks, 'kernel_stats': stats, 'fault_causes': [f[0] for f in faults],
              'growths_per_population': per_population, 'growth_boot_table_growths': growths,
              'sha256': hashes,
              'source_sha256': {str(q.relative_to(HERE)): hashlib.sha256(q.read_bytes()).hexdigest()
                                for q in [Path(__file__), HERE/'node-contract.c', HERE/'run-staged.py',
                                          HERE/'trap_platform.py', HERE/'trap-vexec.sh']},
              'gate_sha256': hashlib.sha256(gate_text.encode()).hexdigest(),
              'node_count': a.node_count,
              'scope': 'one hart, the trap route, the kernel\'s paged lifetime table'}
    (a.work/'result.json').write_text(json.dumps(result, indent=2) + '\n')
    for name, ok in checks.items(): print(('PASS ' if ok else 'FAIL ') + name)
    return 0 if all(checks.values()) else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--qemu', type=Path, required=True)
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--adapter', type=Path, required=True)
    p.add_argument('--application', type=Path, required=True)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--timeout', type=int, default=600)
    # vp2 caps the flat lifetime table at 65536 records (a 16-bit node index), so 70000 cannot be
    # the count everywhere. Default unchanged for QEMU; silicon and its QEMU prediction run 60000.
    # The value is substituted into the gate script AND recorded, and the live-population check
    # below is built from it -- a hardcoded 70000 there would silently pass or fail on a different
    # count rather than comparing like with like.
    p.add_argument('--unpinned', action='store_true', help='load the module with unpinned=1 and require it to report so')
    p.add_argument('--node-count', type=int, default=70000)
    trap_platform.add_route_argument(p)
    a = p.parse_args()
    if a.route == 'trap':
        return trap_main(p, a)
    a.work.mkdir(parents=True, exist_ok=False)
    stage = a.work / 'stage'; stage.mkdir()
    inputs = {'qemu': a.qemu, 'application': a.application,
              'launcher': a.adapter/'capstone-vexec',
              'module': a.adapter/'module/capstone_vm.ko',
              **{n: a.images/n for n in ('Image', 'fw_jump.elf', 'rootfs.ext2')}}
    hashes = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in inputs.items()}
    for src, name in ((inputs['application'], 'node.dom'),
                      (inputs['launcher'], 'capstone-vexec'),
                      (inputs['module'], 'capstone_vm.ko')):
        shutil.copy2(src, stage/name)
    gate_text = (SCRIPT.replace('__NODE_COUNT__', str(a.node_count))
                 .replace('__MODULE_ARGS__', memory_mode.args(a.unpinned))
                 .replace('__MODE_ECHO__', memory_mode.echo('NODE_')))
    assert '__NODE_COUNT__' not in gate_text, 'node count not substituted'
    (stage/'gate.sh').write_text(gate_text)
    run = subprocess.run([os.environ.get('PYTHON', 'python3'),
        str(HERE/'run-staged.py'), '--qemu', str(a.qemu), '--images', str(a.images),
        '--stage', str(stage), '--work', str(a.work/'guest'), '--disk-mib', '64',
        '--timeout', str(a.timeout)])
    log = (a.work/'guest/serial.log').read_text(errors='replace')
    stats = [dict((k, int(v)) for k, v in re.findall(r'(\w+)=(\d+)', line))
             for line in log.splitlines() if line.startswith('CAPSTONE_VM_STATS ')]
    census = [json.loads(line) for line in log.splitlines() if line.startswith('{"version":1,')]
    nm = Path(os.environ['CAPSTONE_LLVM_BIN']) / 'llvm-nm'
    symbols = {}
    for line in subprocess.check_output([str(nm), '--defined-only', str(a.application)], text=True).splitlines():
        fields = line.split()
        if len(fields) == 3:
            symbols[fields[2]] = int(fields[0], 16)
    # the launcher prints ` ra= fp=` after the address when the platform wrote the register
    # slots (2026-10-27); the site is the pc either way
    stale_sites = re.findall(
        r'^capstone-exec: domain fault cause=24 pc=(0x[0-9a-f]+) '
        r'address=0x[0-9a-f]+(?: ra=0x[0-9a-f]+ fp=0x[0-9a-f]+)? entry=(0x[0-9a-f]+)', log, re.M)
    checks = {'completed': run.returncode == 0,
              'growth': 'NODE_EXIT:growth:0' in log and 'NODE_GROWTH_OK' in log,
              'two_live_populations': (log.count('NODE_LIVE:0:%d' % a.node_count) == 2 and
                                       log.count('NODE_LIVE:1:%d' % a.node_count) == 2),
              # node_count_reported (removed 2026-11-25) required `NODE_COUNT_USED <n>`, which no
              # node-contract.c has ever printed: `git log --all -S NODE_COUNT_USED -- capstone` finds the
              # string only in this runner and two docs, never in a .c file. The count the domain used
              # is already read back by two_live_populations (NODE_LIVE:<i>:<n>) and recorded below.
              'stale': 'NODE_EXIT:stale:139' in log and 'NODE_STALE_ACCESS' in log,
              'stale_site': len(stale_sites) == 1 and
                  'cap_node_stale' in symbols and 'domain_main' in symbols and
                  int(stale_sites[0][0], 16) - int(stale_sites[0][1], 16) ==
                  symbols['cap_node_stale'] - symbols['domain_main'],
              'budget_errno': 'NODE_EXIT:budget:0' in log and 'NODE_BUDGET_OK' in log,
              'quota_fault': 'NODE_EXIT:quota:139' in log,
              'causes': re.findall(r'^capstone-exec: domain fault cause=(\d+) ', log, re.M) == ['24', '30'],
              # --stats opens its own empty context: only its initial table
              # should remain visible after each tested process has exited.
              'cleanup': len(census) == 2 and all(
                  s['live_domains'] == s['live_regions'] == s['live_bytes'] ==
                  s['nodes_live'] == s['nodes_retired'] == 0 and
                  s['node_capacity'] == 1024 and s['node_bytes'] == 7 * 4096
                  for s in census),
              'memory_mode_verified': memory_mode.verified(log, a.unpinned, 2),
              'no_contract_failure': 'NODE_FAIL:' not in log}
    if stats:
        s = stats[0]
        checks.update(grew_past_old_limit=s['node_capacity'] > 65536 and s['node_growths'] > 0,
                      recycled=s['collections'] >= 2 and s['reclaimed'] >= 140000,
                      bounded_reuse=s['node_capacity'] < 100000,
                      actual_metadata_bytes=s['node_capacity'] * 16 < s['node_bytes'] < s['node_capacity'] * 17)
    else:
        checks['statistics'] = False
    checks['inputs_unchanged'] = hashes == {
        k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in inputs.items()}
    result = {'schema': 1, 'status': 'PASS' if all(checks.values()) else 'FAIL',
              'checks': checks, 'stats': stats,
              'sha256': hashes,
              'source_sha256': {str(p.relative_to(HERE)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [Path(__file__), HERE/'node-contract.c',
                                          HERE/'run-staged.py']},
              'gate_sha256': hashlib.sha256(gate_text.encode()).hexdigest(),
              'node_count': a.node_count,
              'unpinned': a.unpinned,
              'scope': 'one hart, trusted Linux, process-local paged node store'}
    (a.work/'result.json').write_text(json.dumps(result, indent=2) + '\n')
    for name, ok in checks.items(): print(('PASS ' if ok else 'FAIL ') + name)
    return 0 if all(checks.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
