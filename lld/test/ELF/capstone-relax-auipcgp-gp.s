## Capstone PC-relative gp relaxation (--relax-gp) of an auipcgp derivation:
## `auipcgp cap, %pcrel_hi(x), %gp_scc(label); access %pcrel_lo(label)(cap)`
## becomes `access x - __global_pointer$(gp)` when x lies within 2 KiB of
## __global_pointer$. The marker sits on the auipcgp itself, at its HI20's
## offset, and only that one instruction goes. An unmarked auipcgp is never
## relaxed, nor is an out-of-reach one, nor an auipc carrying a marker on itself
## (its result is an integer, not the accesses' capability).
# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=capstone64 -mattr=+relax,+cap-auipcgp a.s -o a.o
# RUN: llvm-readelf -r a.o | FileCheck %s --check-prefix=RELOC
# RUN: ld.lld --relax-gp --undefined=__global_pointer$ a.o lds -o out
# RUN: llvm-objdump -d -M no-aliases --mattr=+cap-auipcgp --no-show-raw-insn out | FileCheck %s
## Each derivation's label is a symbol (its relocations name it), so objdump prints it
## between the groups; each group starts with CHECK and is exact within.
## Without --relax-gp nothing changes.
# RUN: ld.lld --undefined=__global_pointer$ a.o lds -o out0
# RUN: llvm-objdump -d -M no-aliases --mattr=+cap-auipcgp --no-show-raw-insn out0 | FileCheck %s --check-prefix=OFF

# RELOC:      R_Capstone_PCREL_HI20 {{.*}} foo + 0
# RELOC-NEXT: R_Capstone_RELAX
# RELOC-NEXT: R_Capstone_GP_SCC {{.*}} .Ltmp0 + 0
# RELOC-NEXT: R_Capstone_RELAX

# CHECK-LABEL: <_start>:
## foo, marked, a load and a store: both rebased on gp, the auipcgp gone.
# CHECK-NEXT:  ld a2, -0x800(gp)
# CHECK-NEXT:  sd a2, -0x800(gp)
## bar, at the last reachable byte: rebased.
# CHECK-NOT:   auipc
# CHECK:       lb a2, 0x7ff(gp)
## foo again, unmarked: unchanged.
# CHECK:       auipcgp a1,
# CHECK-NEXT:  ld a2, {{.*}}(a1)
## far, marked but out of reach: unchanged.
# CHECK:       auipcgp a1,
# CHECK-NEXT:  ld a2, {{.*}}(a1)
## An auipc with a marker on its own offset: unchanged.
# CHECK:       auipc a0,
# CHECK-NEXT:  ld a2, {{.*}}(a0)
## A marked auipcgp with a partner that is not relaxable: unchanged.
# CHECK:       auipcgp a1,
# CHECK-NEXT:  ld a2, {{.*}}(a1)
# CHECK-NEXT:  ld a3, {{.*}}(a1)
# CHECK-NEXT:  addi a0, a0, 0x1
# OFF-LABEL: <_start>:
# OFF-NEXT:  auipcgp a1,
# OFF-NEXT:  ld a2,

#--- a.s
.global _start
_start:
.Ltmp0: auipcgp a1, %pcrel_hi(foo), %gp_scc(.Ltmp0)
  ld a2, %pcrel_lo(.Ltmp0)(a1)
  sd a2, %pcrel_lo(.Ltmp0)(a1)
.Ltmp1: auipcgp a1, %pcrel_hi(bar), %gp_scc(.Ltmp1)
  lb a2, %pcrel_lo(.Ltmp1)(a1)
.Ltmp2: auipcgp a1, %pcrel_hi(foo)
  ld a2, %pcrel_lo(.Ltmp2)(a1)
.Ltmp3: auipcgp a1, %pcrel_hi(far), %gp_scc(.Ltmp3)
  ld a2, %pcrel_lo(.Ltmp3)(a1)
.Ltmp4: auipc a0, %pcrel_hi(foo)
  .reloc .Ltmp4, R_Capstone_GP_SCC, .Ltmp4
  .reloc .Ltmp4, R_Capstone_RELAX, 0
  ld a2, %pcrel_lo(.Ltmp4)(a0)
.Ltmp5: auipcgp a1, %pcrel_hi(foo), %gp_scc(.Ltmp5)
  ld a2, %pcrel_lo(.Ltmp5)(a1)
.option push
.option norelax
  ld a3, %pcrel_lo(.Ltmp5)(a1)
.option pop
  addi a0, a0, 1

.section .sdata,"aw"
foo:
  .quad 0
  .space 4087
bar:
  .byte 0
far:
  .quad 0

#--- lds
SECTIONS {
  .text : {*(.text) }
  .sdata 0x200000 : { }
}
