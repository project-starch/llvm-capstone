#!/usr/bin/env python3
"""Compare the virtual four-worker server to native memcached; judge worker faults."""
import argparse
import base64
import hashlib
import gzip
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

APP = Path(__file__).resolve().parents[1]
REPO = APP.parents[3]
VIRTUAL = REPO / 'capstone/runtime/virtual'
sys.path.insert(0, str(VIRTUAL))
import memory_mode
import trap_platform
spec = importlib.util.spec_from_file_location('judge', APP.parents[1] / 'common/application/check-safety.py')
judge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(judge)



# The guest exports CAPSTONE_EXEC_DIAGNOSTICS=1, and since 6f57d1987420 (2026-10-28) the launcher then ends its stderr
# with its own exit line (exec.c: `capstone-exec: exit image=<path> sha256=<hex>`). That line is not the server's
# stderr, so the _stderr checks compare without it: only that exact line, anchored, and only while the guest asks for
# diagnostics. Any other stderr difference still fails.
# On the trap route the launcher is trap-vexec.sh (the kit's capstone-vexec). It prints the same line under the same
# gate from runtime/trap-route-tools 081c21bd1f0e on; a trap-vexec.sh without that change prints none, and the strip
# then removes nothing.
EXEC_DIAGNOSTICS = True
LAUNCHER_EXIT_LINE = re.compile(rb'^capstone-exec: exit image=\S+ sha256=[0-9a-f]{64}$\n?', re.M)


def launcher_stderr_stripped(err):
    return LAUNCHER_EXIT_LINE.sub(b'', err) if EXEC_DIAGNOSTICS else err

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def self_reported_noop(detail):
    """True when a fixture's own mark says its triggering condition never happened.

    mcapp-safety.c marks a no-op with MCAPP_MARK(n, 0xE00xx) -- "triggering condition not
    created", "not linked", "no filler value" -- or 0x7, "the mover waited: the page did not
    move". Every mark a fixture returns for a real outcome is a small value (0x1, 0x20, 0x101,
    0x15b, 0x1ee ...), so the ranges do not overlap. safety-expect.txt says so in prose:
    "A 0xE0018 mark means the triggering condition was not created; 0x7 means the header page
    did not move. Either is a finding about the fixture, never a pass." The RETURN * matcher
    cannot enforce that -- it checks only the fixture prefix -- so fixture 24 passed this gate
    81/81 on the plain arm while never building its orphan (measured 2026-10-13). This is the
    enforcement.
    """
    low = int(detail, 16) & 0xFFFFF
    return low >= 0xE0000 or low == 0x7


def kernel_records(label):
    """Trap route: the guest line that prints the kernel's sublet lines of the case that just ended, then clears the
    ring buffer. The console is quiet (dmesg -n 1), so a protected program's kernel lines (a caught signal that killed
    it, a fault) reach the serial log only this way. The line stands after the case's MC_END line: the judge reads the
    text between MC_BEGIN and MC_END, never these records."""
    return f'dmesg -c | grep "sublet" | sed "s/^/MC_KERNEL:{label}: /"'


def worker_counts(data):
    counts = {}
    for value in re.findall(rb'^MC-WORKER (\d+) conn$', data, re.M):
        n = int(value)
        counts[n] = counts.get(n, 0) + 1
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('build', 'adapter', 'qemu', 'images', 'cross-cc', 'pthread', 'work'):
        p.add_argument('--' + name, type=Path, required=True)
    # virtual: the plain images on the outer revoking heap, judged by the `sublet` predictions.
    # sublet: host/build-sublet.sh's images (patch 0006, Sublet inside slabs.c and cache.c), judged by
    # the `lifetimes` predictions. The worker-marker image and the native controls are the same.
    p.add_argument('--arm', choices=('virtual', 'sublet'), default='virtual')
    p.add_argument('--port', type=int, default=21299)
    p.add_argument('--timeout', type=int, default=1200)
    p.add_argument('--unpinned', action='store_true', help='load the module with unpinned=1 and require it to report so')
    p.add_argument('--native-reference', type=Path,
                   help='Reuse native transcripts from a passing gate with identical native binaries and harness source')
    trap_platform.add_route_argument(p)
    # The module route starts every server as uid 65534 (capstone-job --user), and so does the trap route by default:
    # the kernel's .dom loader admits a program of uid 65534 (twin, 2026-12-03), while memcached refuses to start as
    # root without -u (memcached.c: "must add '-u root' to start as root", exit 64), and -u needs getpwnam, which
    # reads /etc/passwd, outside a protected program's grants. root is kept as the option the migration spec named.
    p.add_argument('--server-user', choices=('root', 'nobody'), default='nobody',
                   help='trap route only: the uid capstone-job starts each server as (default nobody, 65534)')
    p.add_argument('--kernel-arg', action='append', default=[],
                   help='trap route only: an additional kernel word for the guest (repeatable), as run-staged.py '
                        'takes it (sublet.trace_errors=1, say)')
    a = p.parse_args()
    trap = a.route == 'trap'
    if trap:
        if a.unpinned:
            p.error('--unpinned is a module parameter; the trap route has none')
        trap_platform.check_images(a.images)
        trap_platform.check_adapter(a.adapter, job=True)
    elif a.kernel_arg:
        p.error('--kernel-arg is a trap-route option')
    a.work.mkdir(parents=True, exist_ok=False)
    stage = a.work / 'stage'
    stage.mkdir()
    harness_source = APP / 'host/mc-harness/mc-harness.c'
    host_harness = a.work / 'mc-harness-host'
    subprocess.run(['gcc', '-O1', '-Wall', str(harness_source), '-lpthread', '-o', str(host_harness)], check=True)
    subprocess.run([str(a.cross_cc), '-O1', '-Wall', str(harness_source), '-lpthread', '-o', str(stage/'mc-harness')], check=True)
    inputs = dict(launcher=a.adapter/'capstone-vexec', module=a.adapter/'module/capstone_vm.ko',
                  job=a.adapter/'capstone-job', pthread=a.pthread,
                  memcached=a.build/('sublet/memcached.dom' if a.arm == 'sublet' else 'domain/memcached.dom'),
                  marker=a.build/'marker/memcached.dom',
                  safety=a.build/('sublet/memcached-safety.dom' if a.arm == 'sublet'
                                  else 'safety/memcached-safety-virtual.dom'),
                  native=a.build/'native/bin/memcached', native_marker=a.build/'marker/memcached-native',
                  qemu=a.qemu, harness_source=harness_source)
    inputs.update({name: a.images/name for name in ('Image', 'fw_jump.elf', 'rootfs.ext2')})
    if trap:
        del inputs['module'], inputs['rootfs.ext2']
        inputs['rootfs.cpio'] = a.images/'rootfs.cpio'
        for name in ('pthread', 'memcached', 'marker', 'safety'):
            trap_platform.require_image(inputs[name], p)
    for name, filename in [('launcher', 'capstone-vexec'), ('module', 'capstone_vm.ko'),
                           ('job', 'capstone-job'), ('pthread', 'pthread.dom'),
                           ('memcached', 'memcached.dom'), ('marker', 'marker.dom'), ('safety', 'safety.dom')]:
        if name in inputs:
            shutil.copy2(inputs[name], stage/filename)
    flags = ['-l', '127.0.0.1', '-p', str(a.port), '-U', '0', '-m', '64', '-t', '4']
    native = {}
    reference_record = None
    if a.native_reference:
        reference_record = a.native_reference/'result.json'
        recorded = json.loads(reference_record.read_text())
        if recorded.get('status') != 'PASS' or any(
                recorded.get('input_sha256', {}).get(name) != sha(inputs[name])
                for name in ('native', 'native_marker', 'harness_source')):
            p.error('native reference does not match this passing harness/binary combination')
    for label, stop, perturb, marked in [('null1', 'TERM', 'none', False), ('null2', 'TERM', 'none', False),
                                         ('value', 'TERM', 'value', False), ('cas', 'TERM', 'cas', False),
                                         ('usr1', 'USR1', 'none', False), ('marker', 'TERM', 'none', True)]:
        out = a.work / ('native-' + label)
        out.mkdir()
        if a.native_reference:
            for file in (a.native_reference/('native-'+label)).iterdir():
                if file.is_file(): shutil.copy2(file, out/file.name)
        else:
            with (out/'harness.log').open('w') as log:
                subprocess.run([str(host_harness), '--out', str(out), '--port', str(a.port),
                            '--stop', stop, '--perturb', perturb, '--',
                            str(inputs['native_marker' if marked else 'native']), *flags],
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
        native[label] = {f.name: f.read_bytes() for f in out.iterdir() if f.is_file()}
    checks = []

    def check(name, passed):
        checks.append(dict(name=name, passed=bool(passed)))
        print(('PASS ' if passed else 'FAIL ') + name, flush=True)

    reference = native['null1']['transcript.norm']
    check('native_null', reference == native['null2']['transcript.norm'])
    for label in ('value', 'cas'):
        check('oracle_detects_' + label, reference != native[label]['transcript.norm'])
    script = ['#!/bin/sh', 'cd /mnt/vm || exit 1', 'dmesg -n 1',
              'insmod capstone_vm.ko' + memory_mode.args(a.unpinned) + ' || exit 1', memory_mode.echo('MC_'), 'chmod 666 /dev/capstone-vm',
              'export CAPSTONE_EXEC_DIAGNOSTICS=1' if EXEC_DIAGNOSTICS else ':',
              'echo MC_BEGIN:pthread', './capstone-vexec ./pthread.dom', 'echo MC_END:pthread:$?']
    if trap:
        # insmod, the mode lines and the device's mode give way to the admission check and the route line; the
        # kernel's lines of each case follow its MC_END (kernel_records).
        kernel = trap_platform.kernel_sha256(a.images)
        # The trap libc answers epoll with ENOSYS, and libevent's epoll backend then ends the server at startup
        # ("Epoll ADD(1) on fd 7 failed ... Function not implemented"; twin, 2026-12-03): libevent uses poll instead.
        # The guest runs nothing else that reads it (mc-harness does not use libevent; the native servers run on the
        # host).
        script[3:6] = [trap_platform.admit(kernel, 'MC_'), 'export EVENT_NOEPOLL=1']
        script.append(kernel_records('pthread'))
    user = '' if trap and a.server_user == 'root' else ' --user 65534:65534'
    predicted_arm = 'lifetimes' if a.arm == 'sublet' else 'sublet'
    predictions = {}
    for line in (APP/'host/safety-expect.txt').read_text().splitlines():
        words = line.split('#')[0].split()
        if len(words) == 4 and words[0] == predicted_arm:
            predictions.setdefault(int(words[1]), []).append(words[2:])
    if not predictions:
        raise ValueError(f'no {predicted_arm} predictions in host/safety-expect.txt')
    cases = [('normal1', 'memcached', 'TERM', 0), ('normal2', 'memcached', 'TERM', 0),
             ('usr1', 'memcached', 'USR1', 0), ('marker', 'marker', 'TERM', 0)]
    cases += [(f'fx{n}', 'safety', 'TERM', n) for n in sorted(predictions)]
    for label, image, stop, fixture in cases:
        out = '/tmp/mc-' + label
        options = f'--fixture {fixture}' if fixture else f'--stop {stop}'
        # capstone-job forwards TERM, but not USR1; signal its launcher child.
        if not fixture and stop == 'USR1':
            options += ' --signal-child'
        script += [f'echo MC_BEGIN:{label}', f'mkdir -p {out}; chmod 777 {out}',
                   f'CAPSTONE_FAULT_RECORD={out}/fault.txt ./mc-harness --out {out} --port {a.port} {options} -- '
                   f'./capstone-job {out}/job.json{user} -- ./capstone-vexec ./{image}.dom ' + ' '.join(flags),
                   'mc_status=$?',
                   f'[ ! -f {out}/transcript.norm ] || gzip -c {out}/transcript.norm > {out}/transcript.norm.gz',
                   f'for name in transcript.norm.gz status.txt identity.txt job.json server.out server.err fault.txt; do '
                   f'f={out}/$name; [ -f "$f" ] || continue; echo MC_FILE:{label}:$name; base64 "$f"; echo MC_FILE_END; done',
                   f'echo MC_END:{label}:$mc_status'] + ([kernel_records(label)] if trap else [])
    # rmmod's counterpart on the trap route: no protected context is left once every server has ended.
    script += ([trap_platform.leave('MC_')] if trap else ['rmmod capstone_vm', 'echo MC_CLEANUP:$?']) + ['echo VIRTUAL_STAGED_DONE']
    gate = '\n'.join(script) + '\n'
    (stage/'gate.sh').write_text(gate)
    run = subprocess.run([sys.executable, str(VIRTUAL/'run-staged.py'), '--qemu', str(a.qemu.resolve()),
                          '--images', str(a.images.resolve()), '--stage', str(stage),
                          '--work', str(a.work/'guest'), '--timeout', str(a.timeout)]
                         + (['--route', 'trap', *(w for arg in a.kernel_arg for w in ('--kernel-arg', arg))] if trap else []))
    log = (a.work/'guest/serial.log').read_text(errors='replace').replace('\r', '')
    parts = {label: (text, int(status)) for label, text, status in
             re.findall(r'^MC_BEGIN:([^\n]+)\n(.*?)^MC_END:\1:(\d+)\n', log, re.M | re.S)}
    pthread_text, pthread_status = parts.get('pthread', ('', -1))
    if trap:
        check('trap_route_verified', trap_platform.route_verified(log, kernel, 1))
    else:
        check('memory_mode_verified', memory_mode.verified(log, a.unpinned, 1))
    for mark in ('unsupported_clone_refused', 'tls mutex cond tagged_join', 'timed_wait', 'independent_blocking_io', 'private_epoll_events', 'shared_tls_transport', '64_joined_lifetimes'):
        check('pthread_' + mark.replace(' ', '_'), pthread_status == 0 and 'VIRTUAL_PTHREAD_OK ' + mark in pthread_text)
    fixtures = []
    for label, image, stop, number in cases:
        text, status = parts.get(label, ('', -1))
        files = {name: base64.b64decode(data) for name, data in
                 re.findall(r'^MC_FILE:' + label + r':([^\n]+)\n(.*?)^MC_FILE_END\n', text, re.M | re.S)}
        if 'transcript.norm.gz' in files:
            files['transcript.norm'] = gzip.decompress(files.pop('transcript.norm.gz'))
        saved = a.work / label
        saved.mkdir()
        for name, data in files.items():
            (saved/name).write_bytes(data)
        check(label + '_harness', status == 0)
        if not number:
            n = native['marker' if label == 'marker' else 'usr1' if stop == 'USR1' else 'null1']
            check(label + '_protocol', files.get('transcript.norm') == n['transcript.norm'])
            check(label + '_identity', files.get('identity.txt', b'').strip() == b'STAT pointer_size 128' and
                  n['identity.txt'].strip() == b'STAT pointer_size 64')
            job = json.loads(files.get('job.json', b'{}'))
            expected_exit = re.search(rb' exit=(\d+)', n['status.txt'])
            check(label + '_exit', expected_exit and job == dict(version=1, kind='exit', value=int(expected_exit[1])))
            verr = launcher_stderr_stripped(files.get('server.err', b''))
            if label == 'marker':
                nc, vc = worker_counts(n['server.err']), worker_counts(files.get('server.err', b''))
                check('four_workers', nc == vc and set(vc) == set(range(4)))
                check('worker_gate_control', nc != worker_counts(b''))
                stderr = re.sub(rb'^MC-WORKER \d+ conn\n', b'', verr, flags=re.M)
            else:
                stderr = verr
            check(label + '_stderr', stderr == re.sub(rb'^MC-WORKER \d+ conn\n', b'', n['server.err'], flags=re.M) and not files.get('fault.txt'))
        else:
            job = json.loads(files.get('job.json', b'{}'))
            result = dict(kind=job.get('kind'), value=job.get('value'))
            if files.get('fault.txt'):
                result['fault'] = files['fault.txt'].decode().strip()
            stdout = files.get('server.out', b'').decode(errors='replace').replace('MCAPP-', 'FFAPP-')
            diagnostics = text + files.get('server.err', b'').decode(errors='replace')
            try:
                (got, detail, _), info = judge.classify(stdout, diagnostics, result, number)
                passed = all(judge.matches(got, detail, info, *want, number) for want in predictions[number])
            except ValueError as error:
                got, detail, passed = 'ERROR', str(error), False
            fixtures.append(dict(fixture=number, passed=passed, outcome=got, detail=detail,
                                 expected=predictions[number]))
            check(label + '_prediction', passed)
            # A no-op mark fails unless a prediction names that exact mark, which is how a
            # KNOWN no-op is recorded rather than hidden (fixture 23: RETURN 1700007).
            registered = any(want[0] == 'RETURN' and want[1] != '*' and want[1] == detail
                             for want in predictions[number])
            check(label + '_trigger',
                  got != 'RETURN' or registered or not self_reported_noop(detail))
    check('adapter_cleanup', run.returncode == 0 and '\nMC_CLEANUP:0\n' in log)
    record = dict(status='PASS' if all(c['passed'] for c in checks) else 'FAIL', arm=a.arm, unpinned=a.unpinned,
                  route=a.route, **({'server_user': a.server_user, 'kernel_sha256': kernel} if trap else {}),
                  checks=checks, fixtures=fixtures, workers=4, harts=1, virtual_vm_abi=5,
                  native_reference_sha256=sha(reference_record) if reference_record else None,
                  native_transcript_sha256={label: hashlib.sha256(files['transcript.norm']).hexdigest()
                                            for label, files in native.items()},
                  safety_prediction_arm=predicted_arm,
                  known_gaps=(['bipbuffer logical reuse'] if a.arm == 'sublet'
                              else ['nested slab/cache lifetimes', 'bipbuffer logical reuse']),
                  input_sha256={name: sha(path) for name, path in inputs.items()},
                  runner_sha256=sha(Path(__file__)), gate_sha256=hashlib.sha256(gate.encode()).hexdigest(),
                  predictions_sha256=sha(APP/'host/safety-expect.txt'))
    (a.work/'result.json').write_text(json.dumps(record, indent=2) + '\n')
    return 0 if record['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
