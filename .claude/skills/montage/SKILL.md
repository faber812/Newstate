---
name: montage
description: Turn a gameplay recording and a song into a finished short film (1080p60, TikTok). Use when the user sends footage, a Drive link or a song, asks for a new video, a trial, ideas for one, or changes to the last one.
---

Work in `projects/<name>/` (git-ignored). `PY=~/.studio/venv/bin/python`, always from the repository root. If `~/.studio` is missing, run `bash setup.sh erangel` first.

1. **Bring it in.** `$PY -m studio.intake "<link or file>" --name <name>`, song into `projects/<name>/song/`. Copy `projects/_template/brief.md` and fill it from what the user said. Look at the contact sheets.
2. **Read the song.** `$PY -m studio.beats song.m4a --out music.json`. If the user named the words to start from, find them on the separated vocal and put the cut in the quiet gap right before the first word.
3. **Find the fights.** `$PY -m studio.scout projects/<name>/src.mp4`, then look at `fights.jpg`. Take bright scenes with a visible enemy, room before the first shot and 0.5 s after the kill.
4. **One idea.** Write the timeline as a table: video time, picture, which beat it lands on. Kills go on beats by choosing the in-point, not by speeding the fight up. Show the idea in two lines and go on without waiting unless the user asked to choose.
5. **Try the big move cheaply.** Stills first, then a small preview. `studio.world still` takes seconds, a full flight takes 15 minutes. Fix composition on stills.
6. **Build.** The pieces do not depend on each other, so render the flight in the background and do the rest meanwhile:
   - `studio.island` ready flights: `hop` from one fight to the next, `finale` with the whole island; places already shown are gold, so a series fills the island
   - `studio.world` renders them over real terrain, names lying on the ground, clouds to fly through
   - `studio.cut` shot list with exact frames, speed ramps and cloud transitions (`cloud_in`, `cloud_out`)
   - `studio.slowmo` true in-between frames for the best kill, `studio.freeze` camera move inside a frozen frame
   - `studio.gamesound` shots without voices and old music, `studio.mix` song plus game, loudness and peaks
7. **Check.** `$PY -m studio.qa final.mp4 --kills a,b --sheet qa.jpg` must pass. Then look at every seam and every kill frame by frame, and at the first and last picture at full size.
8. **Critic.** If the user allows subagents, run `critic` on the finished file. Otherwise go through `.claude/agents/critic.md` yourself.
9. **Send** the file with one or two sentences: what the idea is, what was checked, what only their ear can judge. Offer the next step, not a menu.

Traps already paid for:
- The recorder drops frames and lags in sound. Shots belong on the frames where the ammo counter drops.
- A frame the recorder dropped shows up as a repeat. Draw it anew from the frame before and the frame after the repeat, and check that those two really differ.
- Clips that were already edited have zoom-blur at the joins. `scout` lists them as cuts; stay clear by 0.15 s.
- White letters on hills break up. Give the word a height (`z`) so it floats level, and turn it to face the final camera.
- Clouds behind a camera that pulls back will hide the subject. Let them thin out over time (`puffs` with two times).
