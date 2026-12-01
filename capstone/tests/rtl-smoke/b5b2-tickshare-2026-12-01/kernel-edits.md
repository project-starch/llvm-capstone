# The HZ=250 kernels (b5b2-tickshare)

`<hdd>/trapk/fpga-hz250` and `<hdd>/trapk/plain-hz250` are `cp -a` copies of `<hdd>/trapk/fpga-final` and
`<hdd>/trapk/plain`. Each copy was taken under the source tree's `.make-payload.lock`. In each copy, the build script
and make-payload script differ from the originals in two ways only:

- the tree path: `W=` points at the copy;
- the config line:
  - Full: `-e NO_HZ_IDLE -e NO_HZ_COMMON` → `-e NO_HZ_IDLE -e NO_HZ_COMMON -d HZ_100 -e HZ_250 --set-val HZ 250`;
  - Plain: `-e HZ_100 --set-val HZ 100` → `-d HZ_100 -e HZ_250 --set-val HZ 250`.

Result, from a diff of each `.config` against its HZ=100 kernel's, with `CONFIG_INITRAMFS_SOURCE` excluded: exactly
these three lines differ.

    < CONFIG_HZ_100=y            > # CONFIG_HZ_100 is not set
    < # CONFIG_HZ_250 is not set > CONFIG_HZ_250=y
    < CONFIG_HZ=100              > CONFIG_HZ=250
