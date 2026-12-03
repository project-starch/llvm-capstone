# tag-expose-bare-2026-12-03

Lever 1 (tag-word write coalescing) on silicon, before any design: three bare images (the sublet-life control, then
capstone-ariane tag-expose at 21 and 64 instructions per store) that read how many cycles the core loses per blind tag
write. `PREREG.md` holds the question, the expected vectors and the grading; `build.sh` rebuilds the images
(`CAPSTONE_RV_CROSS`, and `VP_SRC` to check the test against the capstone-ariane tree); `out/` is not committed.
