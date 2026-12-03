# tag-burst-bare-2026-12-04

Lever 1's burst arms on silicon: the tag-expose sections with the stores in bursts of 8 at gcc's mean density (GIN 1
and 5), plus a continuous one-store-per-two-instructions reference. `PREREG.md` holds the question, the expected vectors
and the grading; `grade-tag-burst.py` grades a session, and `grade-selftest.py` holds its controls; `build.sh` rebuilds
the images (`out/` is not committed).
