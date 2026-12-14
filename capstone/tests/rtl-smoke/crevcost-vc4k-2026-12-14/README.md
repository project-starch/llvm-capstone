# crevcost-vc4k-2026-12-14: revocation cost on the Optimized Full seal (vc4k e4040462f)

*RTL lane, 2026-12-14, at the runtime lane's request. The lead asked to re-measure everything the paper still prints
from P1. One of those numbers is the revocation cost in the appendix "Revoking a subtree": 32 and 39 cycles per object,
129 and 154 ms for 100,000, and 0.58 and 0.69 s for 450,000.*

This kit holds no images of its own. Every image belongs to an earlier kit and is byte-identical to it:
- crevcost-bare-2026-11-28 (dev a0c33d16b2a3), read on b42c8c644: sublet-life, csmint-vm, csmint-vm-nc, csmint-pmp,
  and the ten crevcost-* images;
- crevoke-sstc-exp-2026-12-01, read on eb0eed044: sstc-board, crevx1-4 and crevwin-w0/1/2/4/7;
- b5b2-ldcfix-bare-2026-11-25: b5b2-ldcexc2.

`kit-images-ccv.py` checks every image against PREREG.md's table and its source kit's SHA256SUMS before any board call.
`ccv-grade.py` grades the session from the raw captures.

**Why vc4k needs its own reading.**
- On e4040462f, `core/capstone_sublet_life.sv` (blob e894c3007a04) and `core/anvil_build/capstone_rev_node.anvil`
  (7233a18314d6) are identical to eb0eed044's. So vc4k carries the one-pass CREVOKE (L3, chunk 15) that
  eb0eed044 measured at 41 cycles per node contiguous and 47 scattered.
- eb0eed044..e4040462f still differs in 13 core files (+440/-36), and the record path is among them.
  `load_store_unit.sv` (+184) is the nstag/vc4k verdict array, which snoops the lifetime unit's record reads and writes.
  Records travel through the L1 D$ behind the record TLB. So the eb0eed044 figures do not carry over by file identity.
- L3's campaign status is the lead's. vc4k is the Optimized (Dec 11) Full seal, and the README of crevoke-sstc-exp
  lists L3's divergences from the reference. A campaign seal that carries L3 needs a separate ruling.
