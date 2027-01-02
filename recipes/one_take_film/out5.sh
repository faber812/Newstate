#!/bin/bash
# one picture, two files: with the song (whole) and with the game's sound only (from the first word, under 60 s).  out5.sh
set -e
cd /home/user/Newstate; . ~/.studio/venv/bin/activate; P=projects/bad05; A=${A:-24}; B=${B:-3620}
X="-an -c:v libx264 -profile:v high -level 4.2 -preset medium -crf 16 -maxrate 25M -bufsize 50M -pix_fmt yuv420p -g 120 -bf 2 -color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv"
enc(){ ffmpeg -v error -y -threads 2 -i $P/tmp/all.mkv $1 $X -threads 2 $2; }
enc "" $P/tmp/pic.mp4 & enc "-vf trim=start_frame=$A:end_frame=$B,setpts=PTS-STARTPTS" $P/tmp/pic2.mp4 & wait
mux(){ D=$(ffprobe -v error -show_entries format=duration -of csv=p=0 $1); ffmpeg -v error -y -i $1 -ss $4 -i $2 -map 0:v -map 1:a -c:v copy -c:a aac -b:a 320k -ar 48000 -t $D -movflags +faststart $3; ls -la $3; }
mux $P/tmp/pic.mp4 $P/tmp/film.wav $P/film_1080p60.mp4 0 & mux $P/tmp/pic2.mp4 $P/tmp/film_game.wav $P/film_nosong_1080p60.mp4 $(python3 -c "print($A/60)") & wait
echo OUT5 $(date +%T)
