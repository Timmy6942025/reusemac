#!/bin/sh
# Detached watcher: waits for the 48k enhance run, validates the WAV,
# keeps a backup and makes a small M4A for easy listening.
PID="$1"
cd /Users/Timothy/reusemac || exit 1
while kill -0 "$PID" 2>/dev/null; do sleep 5; done
sleep 5
f=John_enhanced_48k.wav
if [ -f "$f" ]; then
  dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f" 2>/dev/null)
  cp "$f" John_enhanced_48k_backup.wav
  ffmpeg -y -v error -i "$f" -c:a aac -b:a 192k John_enhanced_48k.m4a
  echo "ready: $f duration=$dur  (+ backup wav and m4a)" > listener_ready.txt
else
  echo "missing: $f" > listener_ready.txt
fi
