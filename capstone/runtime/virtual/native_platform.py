"""The names the trap-route runner forms of runtime/trap-route-tools (ed8cc375c2b1) import, answered by
trap_platform.py, so that a runner or tool written against them keeps working on this tree.

The gate runners here import trap_platform directly and select the route with --route; this module only keeps the
older names alive. Unlike those forms it never maps a capstone_vm.X kernel word onto the trap route silently:
trap_platform.kernel_arguments refuses one, because the trap route has no module parameters (the node quotas are
sublet.node_* words, see run-nodes.py). admit() checks that the kernel runs protected programs, but it cannot print
the TRAP_ROUTE line run-arm.sh ROUTE=trap reads back (that needs the booted Image's hash, trap_platform.admit), so a
gate that uses it is refused by that readback rather than passed.
"""
import trap_platform

KERNEL_PARAMETERS = (trap_platform.LOADER_WORD,)
DEFAULT_SUPERVISOR_SLOTS = 1
CPU_PROPERTIES = trap_platform.CPU_PROPERTIES
GUEST_MEMORY = trap_platform.GUEST_MEMORY
WIDE_GRANTS = trap_platform.WIDE_GRANTS
LAUNCHER = trap_platform.LAUNCHER
ADAPTER_FILES = (LAUNCHER,)


def kernel_arguments(supervisor_slots=DEFAULT_SUPERVISOR_SLOTS, extra=()):
    """The trap route's kernel words (the slot count of the module route is ignored)."""
    return trap_platform.kernel_arguments(extra)


def cpu_properties(supervisor_slots=DEFAULT_SUPERVISOR_SLOTS):
    """The trap route's words for QEMU's -cpu string, without the model name."""
    return list(CPU_PROPERTIES)


def supervisor_slots_from_environment():
    """The module route's slot count; the trap route has none."""
    return DEFAULT_SUPERVISOR_SLOTS


def admit():
    """The guest line that stands where `insmod capstone_vm.ko` stood: the kernel must run protected programs."""
    return f'./{LAUNCHER} --platform || exit 1'


def leave(prefix=''):
    """The guest lines that stand where `rmmod capstone_vm; echo <PREFIX>CLEANUP:$?` stood: no protected context
    is left (trap_platform.leave)."""
    return trap_platform.leave(prefix)
