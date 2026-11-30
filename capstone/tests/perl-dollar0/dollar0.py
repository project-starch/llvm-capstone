#!/usr/bin/env python3
"""dollar0.py DIR (nested lane, 2026-11-30): an EXPERIMENT ARM on a perlbench 5.22 tree (B5TL1's own, or perl-full's),
never a port script. Under PERL_CAPSTONE_DOLLAR0_ARGV0_ONLY, perl_parse sets PL_origalen, the area that a write to
$0 may overwrite (mg.c Perl_magic_set, case '0'), to argv[0]'s own string, strlen + 1. Upstream counts the whole
contiguous argv[] + environ[] block, which C does not give argv[0]: on Line B's trap route argv[0]'s capability
covers its string only, so t/op/leaky-magic.t's `local $0 = "thew"` pads past it (cause 28, the lane doc's 2026-11-25
note). The environment copy that upstream forces (my_setenv) is left as it is. Without the define the preprocessed
source is the tree's own. The edit is asserted to match once."""
import sys
from pathlib import Path
p = Path(sys.argv[1]) / 'perl.c'
s = p.read_text()
old = "\t PL_origalen = s ? s - PL_origargv[0] + 1 : 0;\n"
new = ("#ifdef PERL_CAPSTONE_DOLLAR0_ARGV0_ONLY\n"
       "\t /* $0 may overwrite argv[0]'s own string only, the one object C gives it */\n"
       "\t PL_origalen = s ? strlen(PL_origargv[0]) + 1 : 0;\n"
       "#else\n"
       "\t PL_origalen = s ? s - PL_origargv[0] + 1 : 0;\n"
       "#endif\n")
assert s.count(old) == 1, s.count(old)
p.write_text(s.replace(old, new))
print('dollar0: applied to', p)
