#!/bin/bash
# run-build.sh (nested lane, 2026-12-14): both FFmpeg arms with build-ffmpeg-lpf.sh, pinned, one after the other.
T=<hdd>/capstone/nested/t3lpf/ffmpeg
for a in none:0 sublet:1; do n=${a%%:*}; s=${a#*:}
  echo "== $n $(date -u +%FT%TZ)"
  FFAPP_WORK=$T/w-$n FFAPP_SUBLET=$s FFAPP_JOBS=11 taskset -c 16-27,48-59 nice -n 10 bash $T/build-ffmpeg-lpf.sh > $T/build-$n.log 2>&1
  echo "$n rc=$? $(tail -1 $T/build-$n.log)"
done
echo FF-LPF-BUILD-DONE
