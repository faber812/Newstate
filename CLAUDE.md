# Short gameplay films (PUBG: NEW STATE)

The user sends a recording and a song and gets back a finished 1080p60 film for TikTok. Talk to them in Russian, short and casual.
To make a video, use the `montage` skill. Tools live in `studio/`; `bash setup.sh erangel` installs their models into `~/.studio`.

## What the creator always wants
- The whole game frame, stretched to 1920x1080. Never crop the sides, never zoom the gameplay.
- Song from the very first frame, from the word they name, not trimmed after it. Sound is the song and the game only: voice chat and old music come out of the recording, shots stay.
- Fights play whole. Only the blurred joins baked into the recording go; a scene cut down to a stub gets rejected. Every kill is seen from the first shot to the feed line and the caption, and both stay readable under any effect.
- Best opening so far: the camera falls from the map in 3D right onto the creator driving, then the first fight starts.
- Kill effects and transitions as in the best edits: the enemy alone in red in a white world, light running over the real surfaces, flowers and petals, one bullet shot in full 3D. Each is a scene of its own, built properly, never a stock overlay.
- Viewers of the last film disliked its transitions (petals and flashes): a join comes from the game itself, a turn of the recorded camera, a door, a window or one hard cut on a hit. Nothing flies over the whole picture between two fights.
- One big idea of scale made of real things: the map, the light, the camera. Nothing drawn on top that looks cheaper than the game: falling blocks were rejected.
- Calm, bright, few effects. It should not look heavily edited.
- Text in English, a few words. The only nick is the creator's own, in colour. No collabs, nothing childish, no filler.
- The 70 s film in `recipes/kill_film` was approved and posted: that is the level, each next film needs a new main idea. Ideas are shown as finished pictures, not as text.
- 10-15 s for a trial. The last picture thanks the viewers and asks for a follow, in English: THANKS FOR WATCHING, the nick, FOLLOW FOR MORE. The creator asked for this instead of WHERE NEXT?.
- On the island map School reads 67 and Pochinki reads 69. They are names like the others: same size and colour, no joke or question built on them.
- Fights can be joined by island flights through clouds, shown places gold, the rest white. No question on the map unless the creator asks for one.

## Rules for this repository
- It is public. Never commit footage, songs, game maps, Drive links, nicks or anything personal. `projects/*` is ignored except the template.
- Run tools from the repository root with `~/.studio/venv/bin/python -m studio.<tool>`; each prints its help with `-h`.
- Count shots in frames, not seconds. Song beats come from `studio.beats`, never by eye.
- Nobody here can hear. Check sound by measurement and tell the user it needs their ear.
- Nothing goes to the user until `studio.qa` passes and the critic has seen it.
