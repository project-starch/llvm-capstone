#!/usr/bin/env python3
"""gen.py NCAP NPLAIN NBROKEN [full|plain] > units.S (compiler lane, 2027-01-02): the page-straddle entry reproducer's units, for the
LFC get_best_mode crash (runtime's shape). One unit = 128 KiB = two 64 KiB windows (Linux fault-around maps an aligned 64 KiB window of a file-backed text
mapping on a read fault; the .dom text is file-backed, MAP_PRIVATE, and its load base is 64 KiB aligned):
  U+0xe000 S: c.jr ra               sibling stub, run only by mode sib (fault-around maps A, A never enters the ITLB)
  U+0xf000 A: c.jr ra at A+0        stub, run only by mode atouch (A mapped and in the ITLB; I$ line of A+0xfc0 cold)
  U+0xfffe    ENTRY                 4-byte straddler into B, then get_best_mode's own prologue, li a0,0, its epilogue,
                                    byte for byte from the LFC image (0x29fffe..0x2a0028, 0x2a00b2..0x2a00de)
  U+0x10180 B: CALLER               runs first (B mapped, hot), fold_truthop's call-site shape, jal ENTRY, then the checks
Everything else in the unit is zeros and never runs, so in mode cold nothing in A's window has run when ENTRY is reached.
Sets: cap (straddler = cincoffsetimm sp,sp,-0xa0, as LFC), plain (straddler = a 4-byte addi t6,t6,1, then the same
cincoffsetimm on B), broken (straddler = a 4-byte nop: sp never drops, so the check must fire: sp +0xa0, ra slot stale).
CALLER(a0 = ctx cap) returns a mask: bit0 sp differs (ctx.spd, sp restored from s9), bit1 the callee's ra slot
(sp_before-0x10) is not the return address (ctx.slot, ctx.exp), bit 2+k s_k (k = 0..8) not its sentinel.
s9 (sp copy), s10 (ctx copy) are not touched by the callee. The caller saves s0-s11 at 0xa0.. in its 0x180 frame, above
the 0xa0 bytes a broken callee writes into.
ISA plain (the Plain arm, ordinary RV64GC): Plain's own get_best_mode (PLM gcc 0x61cdce): its entry c.addi16sp sp,-0x50
becomes the 4-byte addi sp,sp,-0x50 (set cap = the sp straddler), then its own prologue and epilogue bytes; set plain
= addi t6,t6,1 then that 4-byte addi sp; broken = a 4-byte nop then the rest. The caller: mv for cincoffsetimm copies,
sd/ld for stc/ldc, mv a5,a2 for shrink. The ra slot is sp_before-0x8 (frame 0x50)."""
import sys
ncap, nplain, nbroken = map(int, sys.argv[1:4]); ISA = sys.argv[4] if len(sys.argv) > 4 else 'full'
assert ISA in ('full', 'plain')
PRO = bytes.fromhex('5b2101f606e95b4081085b4891065b4021075b4831055b4041055b4851035b4061035b4871015b408101')
EPI = bytes.fromhex('ca605b340108db3401075b390106db3901055b3a0104db3a01035b3b0102db3b01015b3c01005b21010a8280')
LI_A0_0 = bytes.fromhex('0145')
if ISA == 'plain':
    PRO = (0xfb010113).to_bytes(4, 'little') + bytes.fromhex('86e4a2e026fc4af84ef452f056ec5ae85ee462e0')  # addi sp,sp,-0x50
    EPI = bytes.fromhex('a6600664e2744279a279027ae26a426ba26b026c61618280')
RA_SLOT = -0x10 if ISA == 'full' else -0x8
cpy = (lambda d, r: f'\tcincoffsetimm {d}, {r}, 0') if ISA == 'full' else (lambda d, r: f'\tmv {d}, {r}')
stc, ldc = ('stc', 'ldc') if ISA == 'full' else ('sd', 'ld')
ADDI_T6 = (0x001f8f93).to_bytes(4, 'little')      # addi t6, t6, 1 (4-byte)
NOP4 = (0x00000013).to_bytes(4, 'little')         # addi x0, x0, 0 (4-byte)
CTX_SPD, CTX_SLOT, CTX_EXP, CTX_P = 0, 8, 16, 32  # checked by _Static_assert in strad.c
CALL_OFF = 0x10180; S_OFF = 0xe000; A_OFF = 0xf000; STRIDE = 0x20000
def bytes_dir(b): return '\t.byte ' + ','.join(f'0x{x:02x}' for x in b)
def sentinel(s, i, k): return 0x5a000 + (s << 12 | (i % 256) << 4 | k) % 0x7ffff
out = ['\t.option norelax', '\t.option rvc']
for s, (name, n) in enumerate((('cap', ncap), ('plain', nplain), ('broken', nbroken))):
    out += [f'\t.section .text.strad_{name},"ax",@progbits', '\t.p2align 17', f'\t.globl strad_{name}', f'strad_{name}:']
    for i in range(n):
        u = f'{name}{i}'
        if name == 'cap': callee = PRO + LI_A0_0 + EPI
        elif name == 'plain': callee = ADDI_T6 + PRO + LI_A0_0 + EPI
        else: callee = NOP4 + PRO[4:] + LI_A0_0 + EPI
        out += [f'.Lu_{u}:', f'\t.zero {S_OFF}', '\t.byte 0x82,0x80', f'\t.zero {A_OFF - S_OFF - 2}', '\t.byte 0x82,0x80', '\t.zero 0xffc',
                f'\t.type strad_e_{u},@function', f'strad_e_{u}:', bytes_dir(callee), f'\t.size strad_e_{u}, {len(callee)}',
                f'\t.zero {CALL_OFF - A_OFF - 0xffe - len(callee)}',
                f'\t.type strad_c_{u},@function', f'strad_c_{u}:',
                '\tcincoffsetimm sp, sp, -0x180' if ISA == 'full' else '\taddi sp, sp, -0x180', '\tsd ra, 0x170(sp)']
        out += [f'\t{stc} s{k}, {0xa0 + 16 * k}(sp)' for k in range(12)]
        out += [cpy('s10', 'a0'), cpy('s9', 'sp')]
        out += [f'\tli s{k}, {sentinel(s, i, k)}' for k in range(9)]
        out += [f'\t{ldc} a5, {CTX_P}(s10)', '\tli a1, 7',
                # fold_truthop 0x2a08a8..0x2a08c2
                '\tmv a2, a5', '\tli a4, 4', '\tadd a4, a4, a2', '\tshrink a5, a2, a4' if ISA == 'full' else '\tmv a5, a2', '\tlw a2, 120(a0)', '\tlw a4, 0(a5)',
                '\tsubw a0, a1, s2', '\tsext.w a1, s2', f'\tjal strad_e_{u}',
                f'.Lr_{u}:', '\tli a0, 0', '\tsub t0, sp, s9', f'\tbeqz t0, .Ls_{u}', '\tori a0, a0, 1',
                f'\tsd t0, {CTX_SPD}(s10)', cpy('sp', 's9'),
                f'.Ls_{u}:', f'\tld t1, {RA_SLOT}(s9)', f'.Lp_{u}:', f'\tauipc t2, %pcrel_hi(.Lr_{u})',
                f'\taddi t2, t2, %pcrel_lo(.Lp_{u})', f'\tbeq t1, t2, .Lk_{u}', '\tori a0, a0, 2',
                f'\tsd t1, {CTX_SLOT}(s10)', f'\tsd t2, {CTX_EXP}(s10)', f'.Lk_{u}:']
        for k in range(9):
            out += [f'\tli t1, {sentinel(s, i, k)}', f'\tbeq s{k}, t1, .Lk{k}_{u}', f'\tori a0, a0, {4 << k}', f'.Lk{k}_{u}:']
        out += ['\tld ra, 0x170(sp)'] + [f'\t{ldc} s{k}, {0xa0 + 16 * k}(sp)' for k in range(12)]
        out += ['\tcincoffsetimm sp, sp, 0x180' if ISA == 'full' else '\taddi sp, sp, 0x180', '\tret', f'\t.size strad_c_{u}, .-strad_c_{u}', f'\t.balign {STRIDE}']
out += ['\t.text', '\t.p2align 2',
        # strad_base(set) -> integer address of the set's first unit
        '\t.globl strad_base', '\t.type strad_base,@function', 'strad_base:']
for s, name in enumerate(('cap', 'plain', 'broken')):
    out += [f'\tli t0, {s}', f'\tbne a0, t0, .Lb{s}', f'.Lbp{s}:', f'\tauipc a0, %pcrel_hi(strad_{name})',
            f'\taddi a0, a0, %pcrel_lo(.Lbp{s})', '\tret', f'.Lb{s}:']
out += ['\tli a0, 0', '\tret',
        # strad_run(addr, ctx): tail-jump to a unit's caller with a0 = ctx
        '\t.globl strad_run', '\t.type strad_run,@function', 'strad_run:', '\tmv t0, a0', '\tmovc a0, a1' if ISA == 'full' else '\tmv a0, a1', '\tjr t0',   # movc: mv keeps only the integer of a capability
        # strad_touch(addr): tail-jump to a unit's A+0 stub (c.jr ra)
        '\t.globl strad_touch', '\t.type strad_touch,@function', 'strad_touch:', '\tjr a0',
                '\t.section .note.GNU-stack,"",@progbits']
print('\n'.join(out))
