# env.sh (nested lane, 2026-12-14): Table 3 on the Optimized footing (LPFA). nested/b5b2/env.sh with the SDK, flags and
# tools switched to the compiler lane's LPF arm: perf/cclever/arms/LPF/sdk/capstone-cc (llvm-parity clang, the lp64d SDK
# c4/lp64d/sdk-lp64d, runtime tree c4/wt-lp64d) and the cclever BASE set plus LPF/extra-flags, exactly as LPF's
# compile.txt lines carry them. Source from bash.
for v in $(env | sed -n 's/^\(CAPSTONE_[A-Z0-9_]*\)=.*/\1/p'); do unset "$v"; done
B5=<hdd>/capstone/nested/b5b2
TL=<hdd>/capstone/nested/t3lpf
CC=<hdd>/capstone/perf/cclever/arms/LPF/sdk/capstone-cc
RTINC=<hdd>/capstone/c4/wt-lp64d/capstone/runtime/include
FULLF="-mllvm -capstone-shrinkto-globals -mllvm -capstone-shrinkto-end-adjust=1 -mllvm -capstone-direct-calls -fomit-frame-pointer -mllvm -capstone-drop-redundant-shrink -mllvm -capstone-drop-redundant-shrink-declarations -fjump-tables $(cat <hdd>/capstone/perf/cclever/arms/LPF/extra-flags)"
SCAN=$B5/scan_illegal.py
PIN="taskset -c 16-27,48-59 nice -n 10"
export CAPSTONE_LLVM_BIN=<hdd>/capstone/llvm-parity/bin
FULLF_EQ=$(python3 -c "import sys; w=sys.argv[1].split(); o=[]; i=0
while i<len(w):
  if w[i]=='-mllvm': o.append('-mllvm='+w[i+1]); i+=2
  else: o.append(w[i]); i+=1
print(' '.join(o))" "$FULLF")
