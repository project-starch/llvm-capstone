#!/bin/bash
# qemu-ir.sh (board lane, 2026-12-15): QEMU_BASE "$@" plus the external initrd as the board gets it: IR_FILE raw at 0x98000000.
exec "${QEMU_BASE:?}" "$@" -device loader,file=${IR_FILE:?},addr=0x98000000,force-raw=on
