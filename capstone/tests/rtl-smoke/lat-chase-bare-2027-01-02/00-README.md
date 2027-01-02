# lat-chase-bare-2027-01-02

This kit measures the price of a plain D$ miss on silicon, on Full (e4040462f) and Plain (02aef4d75), with one loop:
a dependent-load chase over one random cycle of 64-byte lines, at eight sizes from 4 KiB to 4 MiB
(`tests/lat-chase.S`; its header explains the design). The L2 and D$-side levers are priced from this number. The only
silicon miss latency on record (E4, 1bfff7776, 2026-09-10) predates the page bitmap, so each of its misses also took a
tag read, and Plain's miss latency was never measured.

It does **not** measure the price of a tag read. The image for that, lat-marked, was withdrawn after simulation (its
CSMINT was refused, so it marked nothing); see `PREREG.md`.

**Siblings:** the B5b-2 bare kits. The wrapper (`inc/`) and `sublet-life`'s image are theirs, byte-identical.

**Images** (`images/`, rebuilt by `build.sh`; `SHA256SUMS`): `sublet-life` (the Full control), `lat-plain` (both arms),
`lat-guardctl` (Plain only: the chain guard's positive control, built with the original recorder-base bug).

**Grading:** `PREREG.md`; `lat-grade.py expected-vectors.json --full <result lines> --plain <result lines>`.
