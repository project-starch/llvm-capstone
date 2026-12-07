# b5b2-final-table: the generator behind the final Line B table

`gen-table.py` builds the "paper vs Line B" table straight from the board captures. It writes `table.md` and
`table.json` next to itself. `CAPSTONE_HDD` defaults to `/mnt/hdd/<account>/capstone`.

What it does:
- **Captures it reads:** `$CAPSTONE_HDD/b5b2linux/` (sessions in `sessions.json`).
- **Which boots it counts:** a boot needs C=ok and done=yes. Its READ line in the session's `orch.txt` must carry this
  capture's uart sha16.
- **Full-test MISS:** counted only with specdiff 1/2 and the board lane's `ft-read-gate.py`.
- **Reference means:** taken from `references.json`, each with its source commit.
- **Errors:** a PASS block with no run time is an ERROR, never a zero. A watched session missing from `sessions.json` is
  reported UNCONFIGURED.

`controls/run-controls.py` runs 23 controls in a symlink mirror and never touches the real directory. Those include
fabricated FAILED, MISS, zero-run and unconfigured sessions, and a positive check against the gapbatch RESULTS table. It
exits 0 only if every control passes, and it writes `controls/out/controls.log` with a timestamp on every run.

`table-final-2026-12-07.md` is the final snapshot cited by b5b2-nb-campaign RESULTS (P1-P7, every row at N = 3).
