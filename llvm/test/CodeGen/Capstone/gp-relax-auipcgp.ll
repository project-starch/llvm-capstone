; -capstone-mark-gp-relaxable with cap-auipcgp: a marked derivation that
; formAUIPCGP fuses into one auipcgp keeps its mark, as
; `auipcgp rd, %pcrel_hi(x), %gp_scc(label)`: the same instruction plus an
; R_Capstone_GP_SCC relocation against its own label, so lld --relax-gp may
; delete it and rebase the accesses on gp. Without the mark the auipcgp is
; plain; without the feature the mark stays on the scc; a derivation the fold
; leaves alone is never marked.
; RUN: llc -mtriple=capstone64 -mattr=+m,+relax,+cap-auipcgp -capstone-gp-free -capstone-image-gp \
; RUN:   -capstone-shrinkto-globals -capstone-shrinkto-end-adjust=1 -capstone-drop-redundant-shrink \
; RUN:   -capstone-drop-redundant-shrink-declarations -verify-machineinstrs \
; RUN:   -capstone-fold-global-lo -capstone-mark-gp-relaxable < %s \
; RUN:   | FileCheck %s --check-prefixes=CHECK,MARK
; RUN: llc -mtriple=capstone64 -mattr=+m,+relax,+cap-auipcgp -capstone-gp-free -capstone-image-gp \
; RUN:   -capstone-shrinkto-globals -capstone-shrinkto-end-adjust=1 -capstone-drop-redundant-shrink \
; RUN:   -capstone-drop-redundant-shrink-declarations -verify-machineinstrs \
; RUN:   -capstone-fold-global-lo < %s | FileCheck %s --check-prefixes=CHECK,OFF
; RUN: llc -mtriple=capstone64 -mattr=+m,+relax -capstone-gp-free -capstone-image-gp \
; RUN:   -capstone-shrinkto-globals -capstone-shrinkto-end-adjust=1 -capstone-drop-redundant-shrink \
; RUN:   -capstone-drop-redundant-shrink-declarations -verify-machineinstrs \
; RUN:   -capstone-fold-global-lo -capstone-mark-gp-relaxable < %s | FileCheck %s --check-prefixes=CHECK,SCC
; The object: the marker sits at the auipcgp's own offset, with the HI20.
; RUN: llc -mtriple=capstone64 -mattr=+m,+relax,+cap-auipcgp -capstone-gp-free -capstone-image-gp \
; RUN:   -capstone-shrinkto-globals -capstone-shrinkto-end-adjust=1 -capstone-drop-redundant-shrink \
; RUN:   -capstone-drop-redundant-shrink-declarations \
; RUN:   -capstone-fold-global-lo -capstone-mark-gp-relaxable -filetype=obj < %s -o %t.o
; RUN: llvm-objdump -dr --mattr=+cap-auipcgp %t.o | FileCheck %s --check-prefix=OBJ

target datalayout = "e-m:e-p:64:128-p200:128:128:128:64-i64:64-i128:128-n32:64-S128-ni:200-A200-P200-G200"
@x = addrspace(200) global i32 0, align 4
@a = addrspace(200) global [4 x i32] zeroinitializer, align 4
declare void @use(ptr addrspace(200)) addrspace(200)

; CHECK-LABEL: load_word:
; MARK:      .Lpcrel_hi[[N:[0-9]+]]:
; MARK-NEXT: auipcgp [[CAP:[a-z0-9]+]], %pcrel_hi(x), %gp_scc(.Lpcrel_hi[[N]])
; MARK-NEXT: lw a0, %pcrel_lo(.Lpcrel_hi[[N]])([[CAP]])
; OFF:       .Lpcrel_hi[[M:[0-9]+]]:
; OFF-NEXT:  auipcgp [[CAP2:[a-z0-9]+]], %pcrel_hi(x){{$}}
; OFF-NEXT:  lw a0, %pcrel_lo(.Lpcrel_hi[[M]])([[CAP2]])
; SCC:       .Lpcrel_hi[[K:[0-9]+]]:
; SCC-NEXT:  auipc [[HI:[a-z0-9]+]], %pcrel_hi(x)
; SCC-NEXT:  scc [[CAP3:[a-z0-9]+]], gp, [[HI]], %gp_scc(.Lpcrel_hi[[K]])
; SCC-NEXT:  lw a0, %pcrel_lo(.Lpcrel_hi[[K]])([[CAP3]])
define i32 @load_word() addrspace(200) {
  %v = load i32, ptr addrspace(200) @x
  ret i32 %v
}

; A load and a store at one offset: one marked auipcgp for both.
; CHECK-LABEL: rmw_elem:
; MARK:      auipcgp [[CAP:[a-z0-9]+]], %pcrel_hi(a+12), %gp_scc(
; MARK:      lw {{[a-z0-9]+}}, %pcrel_lo({{.*}})([[CAP]])
; MARK:      sw {{[a-z0-9]+}}, %pcrel_lo({{.*}})([[CAP]])
define void @rmw_elem() addrspace(200) {
  %q = getelementptr [4 x i32], ptr addrspace(200) @a, i64 0, i64 3
  %v = load i32, ptr addrspace(200) %q
  %w = add i32 %v, 1
  store i32 %w, ptr addrspace(200) %q
  ret void
}

; The address escapes: an auipcgp still forms, unmarked.
; CHECK-LABEL: pass_addr:
; MARK-NOT:  %gp_scc
; MARK:      auipcgp
; MARK-NOT:  %gp_scc
; MARK:      jalr
define void @pass_addr() addrspace(200) {
  call void @use(ptr addrspace(200) @x)
  ret void
}

; OBJ-LABEL: <load_word>:
; OBJ:       auipcgp a0, 0x0
; OBJ-NEXT:  R_Capstone_PCREL_HI20 x
; OBJ-NEXT:  R_Capstone_RELAX *ABS*
; OBJ-NEXT:  R_Capstone_GP_SCC .Lpcrel_hi0
; OBJ-NEXT:  R_Capstone_RELAX *ABS*
; OBJ-NEXT:  lw a0, 0x0(a0)
; OBJ-NEXT:  R_Capstone_PCREL_LO12_I .Lpcrel_hi0
