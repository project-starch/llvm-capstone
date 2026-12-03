"""Running corpus steps on the virtual Capstone platform, all in one boot.

The virtual platform (capstone/runtime/virtual) runs each application as an ordinary Linux task,
started through `capstone-vexec`: a capability fault ends that task and not the guest. So a corpus
run is one boot that executes every control and every case in turn, staged on a read-only disk,
through runtime/virtual/run-staged.py -- the same harness that qualified the platform.

On the trap route (runtime/virtual/trap_platform.py) the kernel runs a protected program through its
.dom loader. A batch loads no module: its script asks the kit's capstone-vexec (a shell script now,
runtime/virtual/trap-vexec.sh) whether the kernel runs protected programs and stops when it does not.

A Batch collects files to stage and named shell steps. execute() returns, per step, the console
text and a result dict shaped like the persistent VM's (`kind`, `value`, `fault`), so a corpus's
observe() reads a virtual step exactly as it reads a physical run. Nothing here judges.

The platform is a kit directory holding exactly what the qualification recorded:
qemu-system-riscv64, images/{Image,fw_jump.elf,initramfs.cpio.gz}, adapter/capstone-vexec, and
optionally adapter/params (see kernel_params()). `trap_platform.py make-kit KIT` writes one.
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from verdicts import sha256

REPO = Path(__file__).resolve().parents[3]
STAGED = REPO / "capstone/runtime/virtual/run-staged.py"
sys.path.insert(0, str(STAGED.parent))
import native_platform  # noqa: E402
import trap_platform  # noqa: E402

FILES = ("qemu-system-riscv64", "images/Image", "images/fw_jump.elf", "images/initramfs.cpio.gz",
         "adapter/capstone-vexec")
BEGIN, END = "@@STEP-BEGIN ", "@@STEP-END "
BOUND = "@@STEP-BOUND "   # a board step killed at its bound (boardvm): it reads as a timeout, never as a signal
STEP_LIMIT = trap_platform.STEP_LIMIT   # a step's watchdog bound when the runner set none, s (CAPSTONE_STEP_TIMEOUT)
NSIG = 64   # Linux _NSIG: the highest signal number a step's 128+N status can carry
PARAMS = "adapter/module/params"   # a board kit: its module's parameters, written through sysfs (boardvm)
KERNEL_PARAMS = "adapter/params"   # a QEMU kit: the loader's parameters, given on the kernel command line
SYSFS = "/sys/module/sublet/parameters"   # the trap route's loader (MODULE_PARAM_PREFIX "sublet.")
BOARD_SYSFS = "/sys/module/capstone_vm/parameters"   # a board kit's module (boardvm)


def kernel_params(kit):
    """A QEMU kit's adapter parameters: adapter/params, in the format of module_params(). The adapter is built into the
    kernel, so execute() puts each on the kernel command line as `sublet.name=value`. The guest script prints the
    read-back of each as `@@PARAM name=<value>`, and the run is refused unless every one reads back as set."""
    return module_params(kit, KERNEL_PARAMS)


def read_back_lines(params):
    """The guest lines that print the read-back of parameters the kernel command line set."""
    return [f"[ -f {SYSFS}/{n} ] && echo \"@@PARAM {n}=$(cat {SYSFS}/{n})\" || "
            f"{{ echo '@@PARAM {n} REFUSED'; echo VIRTUAL_STAGED_DONE; exit 1; }}" for n, _ in params]


def module_params(kit, file=PARAMS):
    """The kit's module parameters: adapter/module/params, one `name=value` per line (# comments allowed). The guest
    script writes each through sysfs right after insmod and prints its read-back as `@@PARAM name=<value>`; the run is
    refused unless every one reads back as set (check_params). No file: no parameters, and the script is unchanged."""
    f = Path(kit) / file
    if not f.is_file():
        return []
    params = []
    for line in f.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.fullmatch(r"([a-z_][a-z0-9_]*)=([A-Za-z0-9]+)", line)
        if not m:
            raise ValueError(f"{f}: {line!r} is not name=value")
        params.append((m.group(1), m.group(2)))
    return params


def param_lines(params):
    """The guest lines that set the parameters and print their read-back; a parameter the module does not have, or a
    write that fails, ends the batch."""
    return [f"[ -f {BOARD_SYSFS}/{n} ] && echo {v} > {BOARD_SYSFS}/{n} && echo \"@@PARAM {n}=$(cat {BOARD_SYSFS}/{n})\" || "
            f"{{ echo '@@PARAM {n} REFUSED'; echo VIRTUAL_STAGED_DONE; exit 1; }}" for n, v in params]


def check_params(params, text):
    """Raise unless every parameter was read back exactly once, as set: a bool reads Y for 1/y/Y and N for 0/n/N, any
    other parameter its own value. A boot whose module did not run the kit's configuration is not a record of it."""
    bools = {"1": "Y", "y": "Y", "Y": "Y", "0": "N", "n": "N", "N": "N"}
    for n, v in params:
        got = re.findall(rf"^@@PARAM {n}=(\S+)$", text, re.M)
        if len(got) != 1 or got[0] not in (v, bools.get(v, v)):
            raise RuntimeError(f"module parameter {n}={v}: read back {got or 'nothing'}; the boot did not run the "
                               f"kit's configuration (or never reached the batch)")


def record_params(record, kit, which=KERNEL_PARAMS):
    """Add the kit's adapter parameters to a platform record, only when it has any (records without stay as before).
    `which` names the kit's parameter file: a QEMU kit's adapter/params (the default), or a board kit's
    adapter/module/params, which boardvm passes."""
    params = module_params(kit, which)
    if params:
        record["module_params"] = " ".join(f"{n}={v}" for n, v in params)
    return record


def platform(kit, compiler, runner):
    """Every platform file's sha256, plus the compiler, the runner and the judge."""
    kit = Path(kit)
    record = {"qemu": sha256(kit / FILES[0]), "kernel": sha256(kit / FILES[1]),
              "firmware": sha256(kit / FILES[2]), "rootfs": sha256(kit / FILES[3]),
              "launcher": sha256(kit / FILES[4]), "module": "built into the kernel"}
    record["compiler"] = sha256(compiler) if compiler and Path(compiler).is_file() else "unrecorded"
    record["runner"] = sha256(runner)
    record["judge"] = sha256(Path(__file__).with_name("verdicts.py"))
    record["profile"] = "virtual"
    return record_params(record, kit)


class Batch:
    def __init__(self, stage):
        self.stage = Path(stage)
        if self.stage.exists():
            sys.exit(f"{self.stage} exists; a batch stages into a fresh directory")
        self.stage.mkdir(parents=True)
        self.steps = []
        self.params = []
        # {step: the runner's own per-run limit, s}. A QEMU batch's guest watchdog kills the step at it (STEP_LIMIT when
        # unset); a board batch bounds each step at this times its kit's BOARD_STEP_MULT (boardvm).
        self.bounds = {}

    def put(self, dest, source=None, text=None):
        """Stage a file, a directory tree, or text at /mnt/vm/<dest>."""
        target = self.stage / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        if text is not None:
            target.write_text(text)
        elif Path(source).is_dir():
            shutil.copytree(source, target, symlinks=False)
        else:
            shutil.copy2(source, target)
        return f"/mnt/vm/{dest}"

    def step(self, name, command):
        if not re.fullmatch(r"[A-Za-z0-9_.+-]+", name) or name in {n for n, _ in self.steps}:
            raise ValueError(f"step name {name!r} must be unique and shell-safe")
        self.steps.append((name, command))

    def script(self, steps=None):
        """The guest script for STEPS (default: every step). Each step runs in its own session under a watchdog
        (trap_platform.step_lines): at its bound, self.bounds[name] or STEP_LIMIT, the watchdog kills the step's
        process group and prints @@STEP-BOUND, which split() reads as a timeout. The boot goes on."""
        lines = ["#!/bin/sh", "cd /mnt/vm || exit 1", "dmesg -n 1",
                 f"./{native_platform.LAUNCHER} --platform || {{ echo VIRTUAL_STAGED_DONE; exit 1; }}",
                 # capstone-vexec prints its `capstone-exec: domain fault cause= pc= ... code=` line only
                 # with diagnostics on; without it a fault is a bare SIGSEGV, which no observe() may read
                 # as the mechanism reporting.
                 "export CAPSTONE_EXEC_DIAGNOSTICS=1"] + read_back_lines(self.params)
        for name, command in (self.steps if steps is None else steps):
            lines += trap_platform.step_lines(name, command, self.bounds.get(name) or STEP_LIMIT)
        lines += ["echo VIRTUAL_STAGED_DONE", ""]
        return "\n".join(lines)

    def execute(self, kit, work, timeout):
        """Run every step, as many per boot as the guest survives. Returns ({name: (text, result)}, serial path,
        completed).

        A fault or a watchdog kill ends one step and the boot goes on. When the guest itself dies (panic, power-off,
        hang), the step it was running reads kind "none" with harness="guest died" -- a harness failure, which no
        observe() reads as a verdict -- and a fresh boot (WORK.boot-N) runs the steps after it. Every boot's serial
        log is appended to WORK/serial.log behind an @@HARNESS-RESTART line. completed is True only when one boot ran
        every step to the end."""
        kit, work = Path(kit), Path(work)
        shutil.copy2(kit / "adapter/capstone-vexec", self.stage / "capstone-vexec")
        (self.stage / "capstone-vexec").chmod(0o755)
        self.params = kernel_params(kit)
        size = sum(f.stat().st_size for f in self.stage.rglob("*") if f.is_file())
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = str(kit) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        env.setdefault("CAPSTONE_QEMU_LOCK", str(Path.home() / ".capstone-locks/qemu.lock"))
        if getattr(self, "domain_lock", None):   # a runner's parallel lane (juliet/run.py --lanes)
            env["CAPSTONE_QEMU_DOMAIN_LOCK"] = self.domain_lock
        Path(env["CAPSTONE_QEMU_LOCK"]).parent.mkdir(parents=True, exist_ok=True)
        limit = max([STEP_LIMIT, *[b for b in self.bounds.values() if b]])

        steps, remaining, completed, n = {}, list(self.steps), True, 0
        while remaining:
            n += 1
            boot_work = work if n == 1 else work.with_name(f"{work.name}.boot-{n}")
            (self.stage / "gate.sh").write_text(self.script(remaining))
            subprocess.run([sys.executable, str(STAGED), "--qemu", str(kit / FILES[0]),
                            "--images", str(kit / "images"), "--stage", str(self.stage),
                            "--work", str(boot_work), "--timeout", str(timeout), "--step-limit", str(limit),
                            "--disk-mib", str(max(1024, (size >> 20) * 2 + 256)),
                            # the cases write to /tmp from the read-only stage
                            "--kernel-arg", native_platform.WIDE_GRANTS,
                            *[word for n_, v in self.params for word in ("--kernel-arg", f"sublet.{n_}={v}")]],
                           env=env)
            serial = boot_work / "serial.log"
            text = serial.read_text(errors="replace").replace("\r\n", "\n") if serial.exists() else ""
            if n > 1:
                with (work / "serial.log").open("a") as log:
                    log.write(f"\n{trap_platform.RESTART}{n} after a dead guest\n{text}")
            check_params(self.params, text)
            finished = "\nVIRTUAL_STAGED_DONE\n" in text
            completed = completed and finished
            booted = split(text)

            ran = 0
            for name, _ in remaining:
                if name not in booted:
                    break
                ran += 1
                steps[name] = booted[name]
                if not re.search(rf"{re.escape(END)}{re.escape(name)} \d+$", text, re.M):   # began, never ended
                    booted[name][1]["harness"] = "guest died"
                    steps[name] = (booted[name][0] + f"\n[harness] the guest died during this step (boot {n})\n",
                                   booted[name][1])
                    break
            if ran == 0:
                break   # the boot began no step: a broken platform, not something a restart fixes
            remaining = remaining[ran:]
        return steps, work / "serial.log", completed


def split(serial):
    """{step: (text, result)} for every step that BEGAN. A step that began and never ended (the
    boot timed out or the guest died) gets kind 'none', which no observe() reads as a run.
    The END marker is matched wherever it starts on its line: the script echoes it straight after `cat /tmp/step.out`,
    so a step whose output lacks a final newline puts it mid-line ("(unknown):0: @@STEP-END ..."). Anchored at the line
    start, such a step never closed, ran to the end of the transcript, and swallowed every later step."""
    steps = {}
    for m in re.finditer(rf"^{re.escape(BEGIN)}(\S+)\n(.*?)(?:{re.escape(END)}\1 (\d+)$|\Z)",
                         serial, re.S | re.M):
        name, text, rc = m.group(1), m.group(2), m.group(3)
        fault = next((l.strip() for l in text.splitlines() if "domain fault cause=" in l), None)
        if rc is None or f"{BOUND}{name} " in text:
            result = {"kind": "none"}
            text += "\n[runner] TIMEOUT\n"
        else:
            rc = int(rc)
            # $? is 128+N for a child killed by signal N, but also a plain exit status above 128: perl's panic exits
            # 255 and read as "signal 127", which no signal is. Only 129..128+NSIG (Linux: 64) can be a signal; above
            # that it is an exit. 129..192 stays ambiguous here (capstone-job's WIFSIGNALED, the persistent-VM path,
            # is not in a batch): a program exiting with such a status reads as a signal.
            result = {"kind": "signal", "value": rc - 128} if 128 < rc <= 128 + NSIG else {"kind": "exit", "value": rc}
        if fault:
            result["fault"] = fault
        # the kernel refused an access through the program's reference and the program went on
        # (trap-vexec.sh's `kernel fault` lines): counted apart from caught and missed
        kernel = [l.strip() for l in text.splitlines() if "capstone-exec: kernel fault " in l]
        if kernel:
            result["kernel_faults"] = kernel
        steps[name] = (text, result)
    return steps
