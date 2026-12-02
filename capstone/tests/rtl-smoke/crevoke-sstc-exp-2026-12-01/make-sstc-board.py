import sys
def main():
    src, dst = sys.argv[1], sys.argv[2]
    s = open(src).read()
    edits = [
        ('#include "test_macros.h"\n', '#include "test_macros.h"\n#include "asm_insn.h"\n'),
        ('RVTEST_PASS\nfail:\nRVTEST_FAIL\n',
         '# board form: the verdict goes to the recorder (the failure path of the test is a tohost store, silent on silicon)\n'
         'li t0, 0x600d\nCAPPRINT(t0)\nCAPPRINT(gp)\nCAPPRINT(t3)                   # 13: time CSR - CLINT mtime\nRVTEST_PASS\n'
         'fail:\nli t0, 0xbad\nCAPPRINT(t0)\nCAPPRINT(gp)\nCAPPRINT(t3)\nRVTEST_PASS\n'),
        ('# sstc.S -- Sstc and the time CSR (2026-12-01)',
         '# sstc-board.S -- the board form of sstc.S (capstone-ariane crevoke-sstc-exp eb0eed044 verif/tests/custom/capstone/sstc.S;\n'
         '# changed only to include the board recorder and to record the verdict: 0x600d or 0xbad, the check number, t3).\n'
         '# sstc.S -- Sstc and the time CSR (2026-12-01)'),
    ]
    for a, b in edits:
        assert s.count(a) == 1, a
        s = s.replace(a, b)
    open(dst, "w").write(s)
main()
