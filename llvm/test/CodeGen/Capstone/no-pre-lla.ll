; -capstone-no-pre-lla: MachineCSE's PRE must not hoist PseudoLLA into a common
; dominator. Plain RISC-V builds a global's address from LUI, which is as cheap as
; a move and so never a PRE candidate; Capstone's PseudoLLA is one instruction
; with no register inputs, so PRE hoists the copies in two blocks into their
; common dominator, where the address then occupies a callee-saved register for
; the whole call. The shape is gcc's bitmap_elt_ior: two abort calls that are not
; noreturn (SPEC's ansidecl.h empties ATTRIBUTE_NORETURN), so the first reaches
; the second, at weights that make the hoist profitable.
; RUN: llc -mtriple=capstone64 -mattr=+m,+cap-auipcgp -O2 -capstone-gp-free -capstone-image-gp -verify-machineinstrs < %s \
; RUN:   | FileCheck %s --check-prefix=PRE
; RUN: llc -mtriple=capstone64 -mattr=+m,+cap-auipcgp -O2 -capstone-gp-free -capstone-image-gp -capstone-no-pre-lla \
; RUN:   -verify-machineinstrs < %s | FileCheck %s --check-prefix=NOPRE

target datalayout = "e-m:e-p:64:128-p200:128:128:128:64-i64:64-i128:128-n32:64-S128-ni:200-A200-P200-G200"

@.str = private unnamed_addr addrspace(200) constant [9 x i8] c"bitmap.c\00", align 1
declare void @fancy_abort(ptr addrspace(200), i32) addrspace(200)
declare i32 @work(ptr addrspace(200)) addrspace(200)

; Default: the string's address is built once in the entry block, in a
; callee-saved register, which costs a second save.
; PRE-LABEL: f:
; PRE:         stc s0,
; PRE-NEXT:    stc s1,
; PRE:         auipc s0, %pcrel_hi(.L.str)
; PRE:       # %bb.1: # %abort1
; PRE-NOT:     %pcrel_hi(.L.str)
; PRE:       # %abort2
; PRE-NOT:     %pcrel_hi(.L.str)
; PRE:       # %ok

; With the option: each abort block builds the address itself, and the entry
; block saves one register.
; NOPRE-LABEL: f:
; NOPRE:         stc s0,
; NOPRE-NOT:     stc s1,
; NOPRE-NOT:     %pcrel_hi(.L.str)
; NOPRE:       # %bb.1: # %abort1
; NOPRE:         auipc {{[a-z0-9]+}}, %pcrel_hi(.L.str)
; NOPRE:       # %abort2
; NOPRE:         auipc {{[a-z0-9]+}}, %pcrel_hi(.L.str)
; NOPRE:       # %ok
define i32 @f(ptr addrspace(200) %p, i32 %a) addrspace(200) {
entry:
  %c1 = icmp eq i32 %a, 0
  br i1 %c1, label %abort1, label %cont, !prof !0
abort1:
  call void @fancy_abort(ptr addrspace(200) @.str, i32 1)
  br label %cont
cont:
  %w = call i32 @work(ptr addrspace(200) %p)
  %c2 = icmp eq i32 %w, 0
  br i1 %c2, label %abort2, label %ok, !prof !0
abort2:
  call void @fancy_abort(ptr addrspace(200) @.str, i32 2)
  br label %ok
ok:
  ret i32 %w
}

!0 = !{!"branch_weights", i32 1, i32 1}
