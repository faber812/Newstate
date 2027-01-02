#!/bin/bash
# base.sh k : quarter k (0..3) of the recording as 1920x1080 normal colours, near lossless, frame numbers kept (part k starts at frame k*1130)
cd "$(git rev-parse --show-toplevel)"; k=$1; n=1130; P=projects/edit04
C=$(ls ~/.studio/hlg_sdr.cube $STUDIO_HOME/hlg_sdr.cube 2>/dev/null | head -1)
ffmpeg -v error -stats -y -threads 2 -ss $(python3 -c "print('%.6f'%max(0,($k*$n-.5)/60))") -i $P/src.mp4 -an -frames:v $n -filter_threads 1 -vf "scale=1920:1080:in_color_matrix=bt2020:in_range=tv:out_range=pc:flags=lanczos+accurate_rnd,format=gbrp16le,lut3d=$C:interp=tetrahedral,scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv444p" -c:v libx264 -preset veryfast -threads 2 -crf 7 -g 15 -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv $P/base/b$k.mkv && echo DONE $k
