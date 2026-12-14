#!/bin/bash
# build-mruby-lpf.sh (nested lane, 2026-12-14): build-mruby.sh on the Optimized footing: t3lpf/env.sh, MRBD_SDK = t3lpf/sdk (a copy of the LPF SDK whose capstone-cc appends the LPF arm's flags), llvm-parity. Its header follows.
# build-mruby.sh (nested lane, 2026-11-25): Fig. 10's mruby revision (0008 at 4.0.0-rc2) for B5b-2: oneop/fig10/build-mruby.sh's
# port tree (fig10/wt; its mruby patches and scripts equal trap/eval ed8cc375c2b1's) with MRBD_SDK = a copy of the trap
# SDK (b5b2/sdk: build-mruby-domain.sh writes spawn-shell.o into the SDK directory, so never the compiler lane's own) and
# MRBD_OPT = -O2, with the Full arm's flags added by b5b2/sdk/capstone-cc (a wrapper of the SDK's own), so the native host build keeps -O2. stock (no MRBD_SUBLET) and prot (MRBD_SUBLET=1); mruby cloned from oneop's
# clone. Each image scanned.
main() {
set -u
source <hdd>/capstone/nested/t3lpf/env.sh
local F=<hdd>/capstone/nested/oneop/fig10 n s
export CAPSTONE_REPO_ROOT=$F/wt RUNTIME_REPO=$F/wt CAPSTONE_TMP_ROOT=$TL/tmp
export CAPSTONE_LLVM_BUILD_DIR=<hdd>/capstone/llvm-parity CAPSTONE_CLANG=<hdd>/capstone/llvm-parity/bin/clang
mkdir -p $TL/tmp
for arm in stock:0 prot:1; do
  n=${arm%%:*}; s=${arm#*:}
  [ -e $TL/mruby/$n ] && { echo "$TL/mruby/$n exists: stop"; return 1; }
  mkdir -p $TL/mruby
  ( export MRBD_ROOT=$TL/mruby/$n MRBD_SDK=$TL/sdk MRBD_PIN=4.0.0-rc2 MRBD_OPT="-O2" \
      MRUBY_MIRROR=$F/mruby/prot/source/src/mruby
    [ $s = 1 ] && export MRBD_SUBLET=1
    $PIN bash $F/wt/capstone/ports/mruby/app/build-mruby-domain.sh ) > $TL/mruby/$n.log 2>&1 || { echo "$n build failed"; tail -15 $TL/mruby/$n.log; return 1; }
  find $TL/mruby/$n -name 'mruby*.dom' -o -name 'mruby' -path '*/bin/*' | head -3
done
find $TL/mruby -path '*/bin/*' -type f -newer $TL/build-mruby-lpf.sh | xargs -r sha256sum
}
main "$@"; exit
