#!/usr/bin/env python3
"""grade-lineb.py (nested lane, 2026-12-01): grades a board capture of a Line B corpus overlay against the twin's
reading of the same overlay, cell by cell, with the readers that read the twin.

  grade-lineb.py emit TWINLOG PRED.json READER ARGS...
      Runs READER ARGS (one word of them the literal LOG, which becomes the log's path; e.g. `lineb-cases.v8.py read
      LOG lb2/sq-pools`, or `read-pgmm.py LOG`) on TWINLOG with --json, and writes PRED.json: the reader
      command, the twin log's sha256 and every cell (label, arm, case, layer) -> [verdict, reason]. Refuses an existing
      PRED.json, a reader exit other than 0, and a reading with no cell.
  grade-lineb.py grade BOARDLOG PRED.json OUTDIR
      Runs the same reader on BOARDLOG (OUTDIR/read.txt, OUTDIR/read.json) and compares [verdict, reason] per cell.
      Prints every differing cell with both readings and the board's detail, then a tally.
      Exit 0: every predicted cell read, and equal. Exit 1: a cell differs, or the board read a cell the twin did not.
      Exit 2: the reader exited 2 (a stage or a step absent: a boot that stopped part-way), or a predicted cell has no
      reading. Any other reader status is reported and exits 2.
The readers cut the console's splices themselves (clean(), read-ticklog.py's rules); this script adds no repair."""
import hashlib, json, subprocess, sys
from pathlib import Path

C = Path('<hdd>/capstone/nested/b5b2/corpus')


def key(r):
    return '|'.join(str(r.get(k, '')) for k in ('label', 'arm', 'case', 'layer'))


def run(reader, log, js, out_txt=None):
    assert reader.count('LOG') == 1, reader
    r = subprocess.run(['python3', *[log if w == 'LOG' else w for w in reader], '--json', str(js)],
                       capture_output=True, text=True, cwd=C)
    if out_txt:
        Path(out_txt).write_text(r.stdout + r.stderr)
    return r.returncode


def cells(js):
    rows = json.loads(Path(js).read_text())
    rows = rows['rows'] if isinstance(rows, dict) else rows
    out = {}
    for r in rows:
        k = key(r)
        assert k not in out, f'duplicate cell {k}'
        out[k] = r
    return out


def main():
    a = sys.argv[1:]
    if a[:1] == ['emit'] and len(a) >= 4:
        log, pred, reader = a[1], Path(a[2]), a[3:]
        assert not pred.exists(), pred
        tmp = pred.with_suffix('.read.json')
        rc = run(reader, log, tmp, pred.with_suffix('.read.txt'))
        if rc != 0:
            sys.exit(f'STOP the reader exited {rc} on the twin log')
        cs = cells(tmp)
        if not cs:
            sys.exit('STOP no cell in the twin reading')
        pred.write_text(json.dumps(dict(reader=reader, twin_log=str(Path(log).resolve()),
                                        twin_log_sha256=hashlib.sha256(Path(log).read_bytes()).hexdigest(),
                                        cells={k: [r.get('verdict'), r.get('reason')] for k, r in sorted(cs.items())}),
                                   indent=1) + '\n')
        print(f'emitted {len(cs)} cells to {pred}')
        return 0
    if a[:1] == ['grade'] and len(a) == 4:
        log, pred, out = a[1], json.loads(Path(a[2]).read_text()), Path(a[3])
        out.mkdir(parents=True, exist_ok=False)
        rc = run(pred['reader'], log, out / 'read.json', out / 'read.txt')
        print(f'CAPTURE {log} sha256 {hashlib.sha256(Path(log).read_bytes()).hexdigest()} reader rc={rc}')
        if rc == 2 or not (out / 'read.json').is_file():
            print('GRADE 2: the reader found a stage or a step absent (a boot that stopped part-way)')
            return 2
        if rc != 0:
            print(f'GRADE 2: reader status {rc}, which this grader does not define')
            return 2
        got, want = cells(out / 'read.json'), pred['cells']
        missing = sorted(set(want) - set(got)); extra = sorted(set(got) - set(want)); diff = []
        for k in sorted(set(want) & set(got)):
            g = [got[k].get('verdict'), got[k].get('reason')]
            if g != want[k]:
                diff.append(k)
                print(f'DIFF {k}: twin {want[k]} board {g} ({str(got[k].get("detail", ""))[:120]})')
        for k in extra:
            print(f'EXTRA {k}: board {[got[k].get("verdict"), got[k].get("reason")]}, no twin cell')
        for k in missing:
            print(f'MISSING {k}: twin {want[k]}, no board reading')
        tally = {}
        for r in got.values():
            t = (r.get('label', r.get('arm')), r.get('verdict')); tally[t] = tally.get(t, 0) + 1
        print('TALLY ' + ' '.join(f'{l}:{v}={n}' for (l, v), n in sorted(tally.items(), key=str)))
        print(f'CELLS predicted {len(want)} read {len(got)} equal {len(set(want) & set(got)) - len(diff)} '
              f'differ {len(diff)} extra {len(extra)} missing {len(missing)}')
        g = 2 if missing else (1 if diff or extra else 0)
        print(f'GRADE {g}')
        return g
    sys.exit(__doc__)


sys.exit(main())
