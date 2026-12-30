# Short gameplay films (PUBG: NEW STATE)

The user sends a recording and a song and gets back a finished 1080p60 film for TikTok. Talk to them in Russian, short and casual.
To make a video, use the `montage` skill. Tools live in `studio/`; `bash setup.sh erangel` installs their models into `~/.studio`.

## What the creator always wants
- The whole game frame, stretched to 1920x1080. Never crop the sides, never zoom the gameplay.
- Song from the very first frame, from the word they name, not trimmed after it. Sound is the song and the game only: voice chat and old music come out of the recording, shots stay.
- The first moment plays whole. Every kill is seen from the first shot to the feed line and the caption.
- One big idea of scale made of real things: the map, the light, the camera. Nothing drawn on top that looks cheaper than the game: falling blocks were rejected.
- Calm, bright, few effects. It should not look heavily edited.
- Text in English, a few words. The only nick is the creator's own, in colour. No collabs, nothing childish, no filler.
- 10-15 s for a trial, and the last picture gives viewers something to answer in the comments.
- The "WHERE NEXT?" series: fights joined by island flights through clouds, shown places gold, the rest white. Viewers name the next one.

## Rules for this repository
- It is public. Never commit footage, songs, game maps, Drive links, nicks or anything personal. `projects/*` is ignored except the template.
- Run tools from the repository root with `~/.studio/venv/bin/python -m studio.<tool>`; each prints its help with `-h`.
- Count shots in frames, not seconds. Song beats come from `studio.beats`, never by eye.
- Nobody here can hear. Check sound by measurement and tell the user it needs their ear.
- Nothing goes to the user until `studio.qa` passes and the critic has seen it.
