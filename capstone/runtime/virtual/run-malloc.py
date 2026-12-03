#!/usr/bin/env python3
"""Qualify mallocng's public behavior, tag preservation and object lifetimes.

The former slot-registry/recycled-mapping implementation tests are retired with
that implementation. These tests exercise the allocator's externally visible
contract and retain the same-address reuse and service-boundary controls.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import memory_mode
import trap_platform
HERE=Path(__file__).resolve().parent
# Retired on the trap route: the hot-service-control case (its control asks the module for a service,
# __capstone_vm_wait, which the trap runtime does not have) and the two checks that read the module launcher's
# CAPSTONE_VM_TRACE boundary records in the hot intervals (local_fast_path, service_control).
TRAP_RETIRED_CASES=('hot-service-control',)

def image_abi(path):
    data = path.read_bytes()
    if data.count(b'CPONVVM7') != 1:
        raise ValueError(f'{path}: missing or ambiguous virtual image ABI magic')
    return 7

def fault_offset(application, config):
    bindir = Path(config['cc']).parent
    symbols = subprocess.check_output([str(bindir/'llvm-nm'), str(application)], text=True)
    symbol = re.search(r'^([0-9a-fA-F]+) [A-Za-z] cap_malloc_fault_store$', symbols, re.M)
    headers = subprocess.check_output([str(bindir/'llvm-readelf'), '-l', str(application)], text=True)
    loads = [int(line.split()[2], 16) for line in headers.splitlines() if line.strip().startswith('LOAD ')]
    if not symbol or not loads:
        raise ValueError('cannot identify the denial instruction and image load base')
    return int(symbol[1], 16) - min(loads)

def grade(log, cases, lifetimes, store_offset=None):
    results={}
    for name in cases:
        rows=re.findall(r'MALLOC_CASE:'+re.escape(name)+r'\n(.*?)MALLOC_EXIT:'+re.escape(name)+r':(\d+)\n',log,re.S)
        if len(rows)!=1: results[name]=False; continue
        body,rc=rows[0]; rc=int(rc)
        if name in ('ok','population','churn','hot','hot-service-control','nested-ok','native'):
            marker={'ok':'MALLOC_TAG_COPY_OK','population':'MALLOC_POPULATION_OK','churn':'MALLOC_CHURN_OK','nested-ok':'MALLOC_SURVIVED:nested-ok','native':'MALLOC_TAG_COPY_OK'}.get(name,'MALLOC_HOT_END')
            results[name]=rc==0 and marker in body and 'MALLOC_FAIL' not in body and 'domain fault' not in body
            continue
        expected=28 if name=='bounds' else 2 if name=='interior-free' else 25
        if not lifetimes:
            if name in ('stale','inplace-stale','reuse-stale','reuse-free'):
                results[name]=rc==0 and 'MALLOC_SURVIVED:'+name in body and 'domain fault' not in body
                continue
            # mallocng invalidates the freed slot header; its second metadata
            # lookup dereferences an untagged pointer (not a lifetime denial).
            if name=='stale-free': expected=24
        # The intended action must be reached; an allocation/setup fault is not a catch.
        ready='MALLOC_FAULT_READY:'+name+'\n'
        after=body.split(ready,1)[1] if ready in body else ''
        causes=[int(n) for n in re.findall(r'domain fault cause=(\d+)',after)]
        results[name]=rc==139 and causes==[expected] and 'MALLOC_FAIL' not in body
        if store_offset is not None and name in ('stale','inplace-stale','remap-stale','bounds','reuse-stale','nested-stale','nested-grandchild'):
            sites = re.findall(r'domain fault cause=\d+ pc=0x([0-9a-f]+).*?code=0x([0-9a-f]+)-', after)
            results[name] = results[name] and len(sites)==1 and int(sites[0][0],16)-int(sites[0][1],16)==store_offset
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('adapter','application','native','qemu','images','work'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--sdk',type=Path,required=True)
    p.add_argument('--timeout',type=int,default=1800)
    p.add_argument('--skip-churn',action='store_true')
    p.add_argument('--malloc-count',type=int,default=70000)
    p.add_argument('--exact-bounds',action=argparse.BooleanOptionalAction,default=False)
    p.add_argument('--unpinned',action='store_true')
    trap_platform.add_route_argument(p)
    a=p.parse_args()
    trap=a.route=='trap'
    if a.malloc_count<1:p.error('--malloc-count must be positive')
    config=json.loads((a.sdk/'sdk.json').read_text())
    lifetimes=config['heap_lifetimes']
    if trap:
        if a.unpinned:p.error('--unpinned is a module parameter; the trap route has none')
        trap_platform.check_images(a.images)
        trap_platform.check_adapter(a.adapter)
        # The trap loader's own checks (dom_parse) in place of the module image magic.
        trap_platform.require_image(a.application,p)
        abi=None
    else:
        abi=image_abi(a.application)
    offset=fault_offset(a.application,config)
    if not config['heap_object_bounds']:
        p.error('this denial suite requires object bounds; use public/nested controls for the mapping-authority arm')
    cases=['native','ok','population','hot','hot-service-control']+([] if a.skip_churn else ['churn'])
    cases+=['stale','stale-free','inplace-stale','remap-stale','bounds','interior-free','reuse-stale','reuse-free','nested-ok','nested-stale','nested-grandchild','nested-double']
    if trap:cases=[c for c in cases if c not in TRAP_RETIRED_CASES]
    a.work.mkdir(parents=True,exist_ok=False); stage=a.work/'stage';stage.mkdir()
    inputs={'capstone-vexec':a.adapter/'capstone-vexec','capstone_vm.ko':a.adapter/'module/capstone_vm.ko','malloc.dom':a.application,'native':a.native}
    if trap:del inputs['capstone_vm.ko']
    for name,path in inputs.items():shutil.copy2(path,stage/name)
    gate=['#!/bin/sh','cd /mnt/vm || exit 1','dmesg -n 1',f'insmod capstone_vm.ko {memory_mode.args(a.unpinned)} || exit 1',memory_mode.echo('MALLOC_'),f'export CAPSTONE_MALLOC_COUNT={a.malloc_count}']
    for name in cases:
        gate+=['echo MALLOC_CASE:'+name, './native ok' if name=='native' else ('CAPSTONE_VM_TRACE=1 ' if name in ('hot','hot-service-control') else '')+'./capstone-vexec malloc.dom '+name+(' may-survive' if not lifetimes else ''),'echo MALLOC_EXIT:'+name+':$?']
    gate+=['rmmod capstone_vm','echo MALLOC_CLEANUP:$?','echo VIRTUAL_STAGED_DONE']
    gate='\n'.join(gate)+'\n'
    if trap:
        # insmod and the mode lines: the admission check and the route line; rmmod: no protected context is left; the
        # launcher trace of the hot cases has no counterpart.
        kernel=trap_platform.kernel_sha256(a.images)
        gate=trap_platform.substitute(gate,f'insmod capstone_vm.ko {memory_mode.args(a.unpinned)} || exit 1\n'+memory_mode.echo('MALLOC_')+'\n',trap_platform.admit(kernel,'MALLOC_')+'\n')
        gate=trap_platform.substitute(gate,'rmmod capstone_vm\necho MALLOC_CLEANUP:$?\n',trap_platform.leave('MALLOC_')+'\n')
        gate=trap_platform.substitute(gate,'CAPSTONE_VM_TRACE=1 ./capstone-vexec malloc.dom hot','./capstone-vexec malloc.dom hot')
    (stage/'gate.sh').write_text(gate)
    run=subprocess.run([sys.executable,str(HERE/'run-staged.py'),'--qemu',str(a.qemu.resolve()),'--images',str(a.images.resolve()),'--stage',str(stage.resolve()),'--work',str((a.work/'guest').resolve()),'--timeout',str(a.timeout),'--exact-bounds' if a.exact_bounds else '--no-exact-bounds']+(['--route','trap'] if trap else []))
    log=(a.work/'guest/serial.log').read_text(errors='replace').replace('\r','')
    checks=grade(log,cases,lifetimes,offset)
    checks['cleanup']=run.returncode==0 and 'MALLOC_CLEANUP:0\n' in log
    if trap:checks['trap_route_verified']=trap_platform.route_verified(log,kernel,1)
    else:checks['memory_mode']=memory_mode.verified(log,a.unpinned,1)
    checks['no_kernel_fault']='Kernel panic' not in log and 'Oops' not in log
    checks['population_count']=f'MALLOC_COUNT_USED {a.malloc_count}\n' in log
    intervals=re.findall(r'MALLOC_HOT_BEGIN\n(.*?)MALLOC_HOT_END\n',log,re.S)
    kinds=[re.findall(r'CAPSTONE_VM_BOUNDARY kind=(\d+)',x) for x in intervals]
    if not trap:
        checks['local_fast_path']=len(kinds)==2 and kinds[0]==['10']
        checks['service_control']=len(kinds)==2 and '7' in kinds[1]
    result={'status':'PASS' if all(checks.values()) else 'FAIL','tests':checks,'checks':checks,'pass':all(checks.values()),'sdk':config,'virtual_vm_abi':abi,'route':a.route,'fault_store_offset':offset,'exact_bounds':a.exact_bounds,'inputs':{name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in inputs.items()}}
    (a.work/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    for name,ok in checks.items():print(('PASS ' if ok else 'FAIL ')+name)
    return 0 if result['pass'] else 1
if __name__=='__main__':raise SystemExit(main())
