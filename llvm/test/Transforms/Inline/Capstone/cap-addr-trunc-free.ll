; -capstone-cap-addr-trunc-free: reading a capability's address is
; `trunc (ptrtoint ptr addrspace(200) to i128) to i64`, a subregister copy in
; codegen, where plain RISC-V has one free `ptrtoint ptr to i64`. The base cost
; model charges the ptrtoint because i128 is not a legal integer, so a function
; that reads pointer addresses costs more to inline than on plain RISC-V (gcc's
; bitmap_element_allocate: 345 against 315, threshold 325). With the option, a
; ptrtoint to i128 whose every user is a trunc to i64 costs nothing. @addrs
; reads four addresses: cost 5 by default, -15 with the option. @mixed also uses
; one i128 whole, so that ptrtoint stays charged and the decision does not move.
; RUN: opt -mtriple=capstone64 -mattr=+m -passes=inline -inline-threshold=0 -S < %s | FileCheck %s --check-prefix=DEFAULT
; RUN: opt -mtriple=capstone64 -mattr=+m -passes=inline -inline-threshold=0 -capstone-cap-addr-trunc-free -S < %s \
; RUN:   | FileCheck %s --check-prefix=FREE

target datalayout = "e-m:e-p:64:128-p200:128:128:128:64-i64:64-i128:128-n32:64-S128-ni:200-A200-P200-G200"

declare void @sink(i64) addrspace(200)
declare void @sink128(i128) addrspace(200)

define i64 @addrs(ptr addrspace(200) %a, ptr addrspace(200) %b, ptr addrspace(200) %c, ptr addrspace(200) %d) addrspace(200) {
  %ia = ptrtoint ptr addrspace(200) %a to i128
  %ta = trunc i128 %ia to i64
  %ib = ptrtoint ptr addrspace(200) %b to i128
  %tb = trunc i128 %ib to i64
  %ic = ptrtoint ptr addrspace(200) %c to i128
  %tc = trunc i128 %ic to i64
  %id = ptrtoint ptr addrspace(200) %d to i128
  %td = trunc i128 %id to i64
  %x = xor i64 %ta, %tb
  %y = xor i64 %tc, %td
  %z = add i64 %x, %y
  %m1 = mul i64 %z, %ta
  %m2 = mul i64 %m1, %tb
  %m3 = mul i64 %m2, %tc
  %m4 = mul i64 %m3, %td
  ret i64 %m4
}

define i64 @mixed(ptr addrspace(200) %a, ptr addrspace(200) %b, ptr addrspace(200) %c, ptr addrspace(200) %d) addrspace(200) {
  %ia = ptrtoint ptr addrspace(200) %a to i128
  %ta = trunc i128 %ia to i64
  call void @sink128(i128 %ia)
  %ib = ptrtoint ptr addrspace(200) %b to i128
  %tb = trunc i128 %ib to i64
  %x = xor i64 %ta, %tb
  %m1 = mul i64 %x, %ta
  %m2 = mul i64 %m1, %tb
  %m3 = mul i64 %m2, %x
  %m4 = mul i64 %m3, %ta
  %m5 = mul i64 %m4, %tb
  ret i64 %m5
}

; DEFAULT-LABEL: define void @caller_addrs(
; DEFAULT:         call addrspace(200) i64 @addrs(
; FREE-LABEL:    define void @caller_addrs(
; FREE-NOT:        call addrspace(200) i64 @addrs(
; FREE:            ret void
define void @caller_addrs(ptr addrspace(200) %a, ptr addrspace(200) %b, ptr addrspace(200) %c, ptr addrspace(200) %d) addrspace(200) {
  %r = call addrspace(200) i64 @addrs(ptr addrspace(200) %a, ptr addrspace(200) %b, ptr addrspace(200) %c, ptr addrspace(200) %d)
  call void @sink(i64 %r)
  ret void
}

; DEFAULT-LABEL: define void @caller_mixed(
; DEFAULT:         call addrspace(200) i64 @mixed(
; FREE-LABEL:    define void @caller_mixed(
; FREE:            call addrspace(200) i64 @mixed(
define void @caller_mixed(ptr addrspace(200) %a, ptr addrspace(200) %b, ptr addrspace(200) %c, ptr addrspace(200) %d) addrspace(200) {
  %r = call addrspace(200) i64 @mixed(ptr addrspace(200) %a, ptr addrspace(200) %b, ptr addrspace(200) %c, ptr addrspace(200) %d)
  call void @sink(i64 %r)
  ret void
}
