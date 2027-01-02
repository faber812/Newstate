---
name: montage
description: Turn a gameplay recording and a song into a finished short film (1080p60, TikTok). Use when the user sends footage, a Drive link or a song, asks for a new video, a trial, ideas for one, or changes to the last one.
---

Work in `projects/<name>/` (git-ignored). `PY=~/.studio/venv/bin/python`, always from the repository root. If `~/.studio` is missing, run `bash setup.sh erangel` first.

1. **Bring it in.** `$PY -m studio.intake "<link or file>" --name <name>`, song into `projects/<name>/song/`. Copy `projects/_template/brief.md` and fill it from what the user said. Look at the contact sheets.
2. **Read the song.** `$PY -m studio.beats song.m4a --out music.json`. If the user named the words to start from, find them on the separated vocal and put the cut in the quiet gap right before the first word. Otherwise map the form first (where every chorus begins, where the song ends) and open on a chorus. The drums are heard `attack_ms` before the grid: that moment belongs on the frame of the kill.
3. **Find the fights.** `$PY -m studio.scout projects/<name>/src.mp4`, then look at `fights.jpg`. Take bright scenes with a visible enemy, room before the first shot and 0.5 s after the kill.
4. **One idea.** Write the timeline as a table: video time, picture, which beat it lands on. Kills go on beats by choosing the in-point, not by speeding the fight up. Show the idea in two lines and go on without waiting unless the user asked to choose.
5. **Try the big move cheaply.** Stills first, then a small preview. `studio.world still` takes seconds, a full flight takes 15 minutes. Fix composition on stills.
6. **Build.** The pieces do not depend on each other, so render the flight in the background and do the rest meanwhile:
   - `studio.island` ready flights: `hop` from one fight to the next, `finale` with the whole island; places already shown are gold, so a series fills the island
   - `studio.world` renders them over real terrain, names lying on the ground, clouds to fly through
   - `studio.cut` shot list with exact frames, speed ramps and cloud transitions (`cloud_in`, `cloud_out`)
   - `studio.slowmo` true in-between frames for the best kill, `studio.retime` any speed curve (also repairs recordings that stutter), `studio.freeze` camera move inside a frozen frame
   - `studio.bloom` with `studio.raster` flowers that grow over the ground round a kill and burst into petals; the same renderer lights any 3D object put into the game picture
   - `studio.gamesound` shots without voices and old music, `studio.mix` song plus game, loudness and peaks
   For anything longer than 20 s render in pieces of one beat (36 frames at 100 BPM), one file each: a correction then costs one piece, not the film. `studio.patch` swaps corrected pieces inside the finished file in half a minute.
7. **Check.** `$PY -m studio.qa final.mp4 --kills a,b --sheet qa.jpg` must pass. Then look at every seam and every kill frame by frame, and at the first and last picture at full size.
8. **Critic.** If the user allows subagents, run `critic` on the finished file. Otherwise go through `.claude/agents/critic.md` yourself.
9. **Send** the file with one or two sentences: what the idea is, what was checked, what only their ear can judge. Offer the next step, not a menu.

Traps already paid for:
- The recorder drops frames and lags in sound. Shots belong on the frames where the ammo counter drops.
- A frame the recorder dropped shows up as a repeat. Draw it anew from the frame before and the frame after the repeat, and check that those two really differ.
- A recorder running at 40 fps shows every third picture twice. Skipping the repeats is not enough: put the pictures back at their true moments (`studio.retime` does it) or the motion limps.
- Number repeated frames with the same reader the film uses. Another seek is off by one, and the wrong frame gets "repaired".
- A game at 90 fps recorded at 60 moves in uneven steps by itself. That is the footage, not a fault of the edit.
- The kill is the frame where the enemy goes down, not the shot. In slow motion the shot lies 5 to 20 frames earlier, so the kill frame needs its own hit from the game's sounds, and a dense song needs a short dip there (`dips` in `studio.mix`).
- An effect that follows depth must not see the buttons and the sight: take the interface out of the depth map first. Keep the feed line and the caption in their own colours above the effect.
- Letters on a 3D object can come out mirrored. Look at a close-up of every name before rendering the shot.
- RIFE on a cut-out part leaves a box where the camera turns. Give it whole pictures, and really render the fastest turns.
- Clips that were already edited have zoom-blur at the joins. `scout` lists them as cuts; stay clear by 0.15 s.
- White letters on hills break up. Give the word a height (`z`) so it floats level, and turn it to face the final camera.
- Clouds behind a camera that pulls back will hide the subject. Let them thin out over time (`puffs` with two times).
- One 1080p RIFE process takes 1.5 GB. Four renders plus three of them end in killed processes on 16 GB.
- `nice` does nothing between separate commands on machines with autogroups. Write the priority into `/proc/<pid>/autogroup` instead.
- A recording that was already edited zooms into its own joins, and the buttons start to slide some frames before the blur. Hold the source before that frame, or the interface jumps at the kill.
- Captions need 0.6 s to be read. Where petals or light fill the picture, lay the feed line and the caption back on top.
- A white world with buttons left in it looks like plaster. Take the whole interface out, or stay in the colours of the game.
- One effect used three times is a stock effect. Give the last kill a picture of its own.
- A tiny bright copy of letters gives a retouched place away. Copy grain only from ground without interface.
- Where half of the ground lies under buttons, do not patch it piece by piece: keep the clean part and let the rest be one smooth surface with a soft edge.
- Letters on frames made by RIFE come out doubled (nick, map names). Render those frames for real.
- Red belongs to the man, not to the vehicle he sits in.
- Look at every letter of a display font before using it in another alphabet: Unbounded has odd Cyrillic letters, Montserrat is clean.
- Joins between fights come out of the game itself: the last turn of one recorded camera runs into the first turn of the next at three to four times the speed, a door leads into a door, a window into a window, or one hard cut sits on a hit of the song. Viewers called petals and white flashes between fights foreign to this game.
- A fast piece needs an open shutter over the real frames (moved along the optical flow), with feed, caption and small map kept sharp. Skipped frames alone look like a stutter.
- Light and snow laid over a recorded place need its camera, its depth in metres and its planes. Pin the depth to a wall and the floor you can measure, then everything hung on them stays in place.
- Snow on the ground also lands on people in dark clothes. Cut the enemy out on every frame first: several prompts vote, then the median with the neighbours moved along the flow.
- Everything far away has the same distance for a wave that runs over the land, so the sky flips in two frames. Give the sky its own delay, from the skyline up.
- The red cloud of a hit keeps the game's own colours. Relit, it turns into flat paint.
- A stretch at normal speed must be exactly 1.000 in the frame table. One key off by .001 turns the whole fight into in-between frames.
- Read a recording with one running reader. A new seek for every frame cost a third of the render time.
- Blender takes 3 GB and one 1080p RIFE process 1.6 GB: three of them next to a render is the limit on 16 GB, tests included.
- Tempo of a slowed song: fit a comb of beats to the onsets over the whole length, then check that every kill lies on it. Two seconds of ear-less guessing were off by a beat.
- A well-known song inside the file gets muted by TikTok. The library often has only a minute of a song, so the version for the app stays under 60 s and carries the game's sound alone; `recipes/sunset_film/short.py` makes it from the finished pieces without a new render.
- Denoising or softening the picture before the upload does not help against TikTok's squeeze: four kinds of filter, squeezed to 720p at 2.5 Mbit/s, came out no better than the untouched film (measured, and one of them looked at). What is left is the high-quality switch on the posting page, or an upload from a computer.
- Seconds come out of a film without a seam where the camera turns twice over the same place: cut from one turn to the other in their fastest frames, same direction, same things in the same spot. Take whole beats in all, so the later kills stay on the song.
- A script named like a standard module (`queue.py`) gets imported by every other script in its folder and runs. Check names against `sys.stdlib_module_names`.
- The game lets a kill caption blink white while it comes up. A dark strip behind the letters must follow time, not the brightness of each frame, or it blinks with it.
- A scope is three things: the tube, its shadow and the picture in it. Light and snow go on the picture only; measure its edge on every frame.
- Do not slow the picture down after a kill: the creator called it lag, and a burst that runs on or breaks off sounds broken. Keep the recorded speed and move the in-point until the kill falls on the beat; one or two percent of stretch between two kills is invisible.
- Before the critic sees the film, look for single frames that differ from both neighbours (`recipes/tree_film/fcheck.py`). It found four faults that contact sheets had missed.
- The caption takes 30 recorded frames to come up. Leave the shot running for a second after the kill, so that caption and feed line can be read.
- When two captions lie over each other in the recording, take the creator's own one from the moment it stands alone and remove the other one with its dark strip.
- The game's banners flash in flat colours for two frames each; in slow motion they become a coloured block. Measure the colour from one frame to the next where nothing else changes and subtract it.
- An outline carried along the motion stays on the ground when the enemy falls. Look at it on the last frame of the scene, not only at the kill.
- `ffmpeg` inside a `while read` loop eats the list of jobs: give it `< /dev/null`.
- Frost or any other recolouring by hue also hits the signs of the game (the orange sprint sign turned white). Keep those places out, and switch a look on at a cut, never inside a shot.
- Measure the song against the loudest ten seconds of the shots (0.4 s windows, sub-bass left out), not by the average of the whole film.
- The pieces of two films fill the disk. Delete the intermediates of a rejected version before the next one is rendered.
- The kill caption has pale yellow letters: a look that works by hue takes them for grass or frost, and an open shutter smears them in fast turns. Cut the letters out of both (`caption()` in `recipes/sunset_film/at.py`).
- A look for indoors may start only when no yard, tree or sky is left in the picture. Go through every scene for green spots at the end (count green pixels per frame).
- The AAC encoder of ffmpeg adds up to 4 dB to single peaks. Encode with `-aac_pns 0 -aac_is 0`, measure the encoded file, not the mix.
- Never move, double or take down shots of a burst: an uneven rhythm of fire is what the creator hears as lag. Measure the recorder's delay on the ammo counter (`recipes/sunset_film/ammo.py`), shift the whole game sound once, and lift the shot nearest to the kill by a few dB. The check takes the nearest clear hit.
- A narrow front of light blinks on walls close to the camera, and depth maps of single frames have a scale of their own, so the front jumps back and forth. One steady scale for the whole move, a quick rise and a slow fade behind the front (`steady.py`, `paint` in `recipes/sunset_film/at.py`).
- A look that works by hue leaves a coloured edge round letters or objects put into the picture. Work out the look on the frame without them, then keep their own area free of it.
- Falling snow over dark or sunlit things reads as scratches on the picture. Let it start with the cold light, not in the golden hour, and leave it out when the camera flies past something close.
- Where the camera flies through an object (a parachute, a wall), close the shutter for those frames and take the glow down: ten smeared frames look like a fault, sharp ones look like a move.
- A sun that comes back in a later scene must stand lower than before. Write its height above the ground line for every scene next to each other.
- End the last fight before the game piles its red banners over the caption. If the caption lies on the small map, take its letters from the median over time and lay them on a dark strip (`recipes/sunset_film/at.py`).
- New words on a finished shot need no new render: turn the tone curve round, put the letters into the light, apply the curve again (`recipes/sunset_film/thanks.py`).
- A recording with `color_transfer=arib-std-b67` is HDR. Taken as plain video its whites stop at 225 and its colours are pale, and every look put on top makes it darker. `python -m studio.hdr clip.mp4` shows both versions side by side.
- Before sending, compare the mean light of every scene with the converted recording (`studio.hdr.vf`). A scene darker than the recording gets called dark, however good the mood is.
- Tint without losing light: divide the tint by its own luminance. Lift dark rooms by the large light only (guided filter), keep the texture on top, or the picture goes milky.
- Frost over whole meadows turns the picture grey, and every patch the mask misses looks like spilled paint. Let it sit on the lit blades only, and look at such an effect at full size, never on a small sheet.
- A look pushes the game's own banners too: a red one under a blue night turns hot pink. Look at the interface round every kill at full size and take such a band back to its own colour.
- An effect that lives only in one part of a scene (beams from a window) must fade in and out. `recipes/sunset_film/jump.py` finds every place where the light jumps and the recording does not.
- Panels of the game are see-through: picture = scene x T + C. Measure both once and lift the panel off (`recipes/turn_film/seethrough.py`); painting over it leaves a patch that stands still while the world moves.
- Before a camera leaves its recorded path, check what the recording really shows there. Fill hidden ground from frames that saw it; mirrored or stretched edges are noticed at once. Keep within about 25 degrees of the recorded view.
- Encoding at a fixed quality can double the file. Cap it (`-crf 16 -maxrate 25M`): 50 s stay near 150 MB, which the phone and TikTok take.
- Made frames fill the disk. Delete the work folders of films that are posted before starting the next one.
- Before the cut of a song is settled, check four moments of it against the picture: the first second (words whole, nothing quiet), the biggest kill (a cymbal or the title word on it), the longest walk (the breath of the song) and the last frame (the song's own ending). Level by beats shows holes, the separated voice shows where the words lie.
- Some guns are 12 to 15 dB quieter in the recording than the others (most likely a silencer) and vanish under a song. Raise their pieces alone, from silence to silence, and compare every kill with the song at 1.5 to 9 kHz. An explosion needs the opposite.
