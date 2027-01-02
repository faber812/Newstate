# Short gameplay films (PUBG: NEW STATE)

The user sends a recording and a song and gets back a finished 1080p60 film for TikTok. Talk to them in Russian, short and casual.
To make a video, use the `montage` skill. Tools live in `studio/`; `bash setup.sh erangel` installs their models into `~/.studio`.

## What the creator always wants
- The whole game frame, stretched to 1920x1080. Never crop the sides, never zoom the gameplay.
- Song from the very first frame, from the word they name, not trimmed after it. No word named: open on the chorus, its best-known words whole from the first frame. A quiet intro, a riff or a verse at the start was sent back as a badly chosen song. Sung words and cymbals fall on kills, and the film ends on the song's own last words, not on a fade. The song stands slightly above the shots, but the whole is not loud (about -14 LUFS). Sound is the song and the game only: voice chat and old music come out of the recording, shots stay and never stop or stutter.
- Fights run at the speed of the recording. Slow motion after a kill was called lag.
- Fights play whole. Only the blurred joins baked into the recording go; a scene cut down to a stub gets rejected. Every kill is seen from the first shot to the feed line and the caption, and both stay readable under any effect.
- Best opening so far: the camera falls from the map in 3D right onto the creator driving, then the first fight starts.
- Kill effects and transitions as in the best edits: the enemy alone in red in a white world, light running over the real surfaces, flowers and petals, one bullet shot in full 3D. Each is a scene of its own, built properly, never a stock overlay.
- Viewers of the last film disliked its transitions (petals and flashes): a join comes from the game itself, a turn of the recorded camera, a door, a window or one hard cut on a hit. Nothing flies over the whole picture between two fights.
- One big idea of scale made of real things: the map, the light, the camera. Nothing drawn on top that looks cheaper than the game: falling blocks were rejected.
- Calm, bright, few effects. It should not look heavily edited.
- Bright and clear comes first: the sunset film was called dark and hard to see. Every fight at least as light as the recording, no haze, no grain, no blur on the camera's turns except right at a join. Colour of the hour is a tint that takes no light away.
- Atmosphere comes from the recording itself: light, colour of the hour, the camera's own turns. The New Year film with a 3D fir tree (`recipes/tree_film`) was rejected as cheap and laggy: relit walls, painted snow, buttons taken out, slow motion, shots cut off, a song that was too loud.
- Text in English, a few words. The only nick is the creator's own, in colour. No collabs, nothing childish, no filler.
- The 70 s film in `recipes/kill_film` was approved and posted: that is the level, each next film needs a new main idea. Ideas are shown as finished pictures, not as text.
- 10-15 s for a trial. The last picture thanks the viewers and asks for a follow, in English: THANKS FOR WATCHING, the nick, FOLLOW FOR MORE. The creator asked for this instead of WHERE NEXT?.
- TikTok took the song out of the sunset film because it sat inside the file, and it squeezed the picture hard. So two files go out: the film with the song, and the same picture under 60 s with the game's sound only. Say from which second the song starts and on which picture its bass lands, so the creator can add it from TikTok's own library.
- A film is a full edit of the footage itself: kills, joins and camera are worked on all the way through, not one effect in the background. Example edits are for their level and principle, the idea has to be our own.
- An example sent after the film of 2027-01-02 has the character himself as its star: he walks out of the dark at the camera with his name beside him, the camera leaves through the door of a helicopter of the game and dives back into its dark inside where the next fight already runs, and a kill is one whole scene seen from outside with both men in it. Our recordings show the creator only from behind, so such a scene needs shots made with the free look button: face to the camera while running, a slow circle round him, shooting seen from the side, an emote.
- Toy-like or giant objects are out: a brass shell that grows with every kill was called childish after two lines of text. Do not pitch ideas in words, show a finished moving piece of 5-10 s.
- Footage arrives as a Drive link or in this chat. Other claude.ai chats and share links cannot be opened from here: ask for the link to the video itself. Drive's player shows a squeezed copy, the file is untouched.
- On the island map School reads 67 and Pochinki reads 69. They are names like the others: same size and colour, no joke or question built on them.
- When one fight exists from two cameras (the creator's own and the opponent's), cut between them and make the changes of camera the best joins of the film. Nothing of a stream's overlays or of another player's nick is made bigger or coloured.
- No standstill where a flight lands: the next scene is led in at the speed it goes on with (`recipes/one_take_film/lead.py`, check with `steps.py`).
- Fights can be joined by island flights through clouds, shown places gold, the rest white. No question on the map unless the creator asks for one.

## Rules for this repository
- It is public. Never commit footage, songs, game maps, Drive links, nicks or anything personal. `projects/*` is ignored except the template.
- Run tools from the repository root with `~/.studio/venv/bin/python -m studio.<tool>`; each prints its help with `-h`.
- Phone recordings are HDR. Read as stored they come out grey and dim: `studio.video.frames` converts them, any ffmpeg call of your own needs the filter from `studio.hdr.vf(path)` first.
- Count shots in frames, not seconds. Song beats come from `studio.beats`, never by eye; lay the song by its `attack_ms`, the grid alone made the music run 30 ms ahead of the kills.
- Nobody here can hear. Check sound by measurement and tell the user it needs their ear.
- Nothing goes to the user until `studio.qa` passes and the critic has seen it.
