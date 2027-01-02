#!/bin/bash
# one encode of the picture, two files: with the song, and with the game's sound only
set -e
cd "$(git rev-parse --show-toplevel)"; P=projects/edit04
for k in 0 1 2 3; do echo "file 'film_$k.mkv'"; done > $P/tmp/list.txt
ffmpeg -v error -stats -y -f concat -safe 0 -i $P/tmp/list.txt -an -c:v libx264 -profile:v high -level 4.2 -preset medium -crf 16 -maxrate 25M -bufsize 50M -pix_fmt yuv420p -g 120 -bf 2 -color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv $P/tmp/pic.mp4
D=$(ffprobe -v error -show_entries format=duration -of csv=p=0 $P/tmp/pic.mp4)
mux(){ ffmpeg -v error -y -i $P/tmp/pic.mp4 -i $1 -map 0:v -map 1:a -c:v copy -c:a aac -b:a 320k -ar 48000 -t $D -movflags +faststart $2; ls -la $2; }
mux $P/tmp/film.wav $P/film_1080p60.mp4 & mux $P/tmp/film_game.wav $P/film_nosong_1080p60.mp4 & wait
echo OUT $(date +%T)
