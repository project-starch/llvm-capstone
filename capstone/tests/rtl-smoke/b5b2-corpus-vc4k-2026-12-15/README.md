# b5b2-corpus-vc4k-2026-12-15: the Line B security corpus on vc4k, board side (runtime lane)

The pre-registration is the nested lane's: nested-workloads 4d89f3e4af61 (lane doc, "The Line B corpus on vc4k"), the six
2026-12-01 board payloads unchanged on vc4k e4040462f, every cell predicted equal to its twin. This folder holds the
orchestrator that runs them (orch-cb.sh, orch-t3v.sh with the corpus groups, grader and gates), the grader shim
(cb-grade.py: grade-lineb.py's argument order) and its stubbed dry run (dry-run.txt), all written before any boot.

Sessions, one per board, the short part-1 overlay first on each: board 1 CB1 then CB4 (fallback b42c8c644), board 2 CB2
then CB5 (14f2ef81a), board 3 CB3 then CB6 (8db8f9cda). Edu lane requests take any of these boards first (the lead,
2026-12-15): a session not yet booted is held for them.
