#!/bin/zsh
# Record bench/demo.sh into media/local-ai-demo.mp4 and .gif, without using the screen.
# asciinema records the terminal in a virtual window and agg renders it, so the GPU and memory
# stay with the models (a browser-based recorder slowed them down on a 32 GB laptop).
# Timings are real: idle time is not compressed.
#
#   ./magic models              # from the Magic app folder; wait about a minute
#   ./bench/record.sh ["question"]
#
# Step 3 shows a model-written answer from personal memories, and it can differ every run. Put
# words that must never appear in a public video in a file, one regex per line, and point
# DEMO_BLOCKLIST at it (keep that file out of git). The recording is retried up to 3 times and
# nothing is written to media/ unless the answer passes.
set -euo pipefail
cd ${0:A:h}/..
Q=${1:-"What have I learned about knowledge graphs?"}
tmp=$(mktemp -d)
for try in 1 2 3; do
  print "Recording (try $try)..."
  asciinema rec --headless --quiet --overwrite --window-size 110x36 \
    -c "DEMO_AUTO=5 DEMO_LOG=$tmp/answer.txt ./bench/demo.sh ${(q)Q}" $tmp/demo.cast
  if [[ -n ${DEMO_BLOCKLIST:-} ]] && grep -qiEf $DEMO_BLOCKLIST $tmp/answer.txt; then
    print "The answer mentioned a blocked word: $(grep -oiEf $DEMO_BLOCKLIST $tmp/answer.txt | sort -u | tr '\n' ' ')"
    continue
  fi
  # --idle-time-limit high: keep real waits (agg shortens pauses over 5 s by default).
  agg --font-size 20 --theme monokai --idle-time-limit 600 --last-frame-duration 8 $tmp/demo.cast media/local-ai-demo.gif
  # GIF frames have variable durations: resample to 30 fps and hold the last frame, or it is lost.
  ffmpeg -v error -y -i media/local-ai-demo.gif -movflags +faststart -pix_fmt yuv420p \
    -vf "fps=30,tpad=stop_mode=clone:stop_duration=8,scale=trunc(iw/2)*2:trunc(ih/2)*2" media/local-ai-demo.mp4
  print "Saved media/local-ai-demo.mp4 and .gif. Step 3 said:\n"; cat $tmp/answer.txt
  rm -rf $tmp; exit 0
done
print "Every try mentioned a blocked word; nothing saved. Try another question."; rm -rf $tmp; exit 1
