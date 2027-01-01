# Recipes: scenes that worked, to copy and change

`kill_film/` is the code of a 70 s film: 13 kills of one recording, every kill on a beat, every transition a scene of its own. It holds no footage, no maps and no names. To use it, copy the folder to `projects/<name>/`, replace `film02` with that name in the paths, put the recording and the song in place (`film.py`, `sound.py` name them) and rewrite the cut table in `film.py`. The nick and its font come from the environment (`NICK`, `NICKFONT`), so they never get into the repository.

| What you see | Files | Notes |
|---|---|---|
| The fall from the island map onto the creator's car, white 3D world turning into the recording | `site.py` `car.py` `dive.py` `fall.py` `upper.py` `intro.py`, camera of the recording from `track0.py` | Blender (`bpy`), about 15 s a frame on 2 cores at 0.75 size, every second frame by `fillin.py` |
| Flowers and grass grow round the enemy, change colour, burst into petals | `c1.py` `bloomshot.py` `geo.py` `depth.py` `track.py` | needs the camera of the shot (pycolmap); 8 to 30 s a frame |
| Petals that cover the cut between any two shots | `wall.py` | camera space, fits anywhere |
| The golden bullet with the name, over a white field or evening dunes with a huge sun | `ridge.py` `dune2.py` `dune2d.py` `figure.py` `figprep.py`, put into the film by `c3.py` `asm.py` | Blender; the bullet must read as a bullet at 390 px: brass, a clear tip, the name along it |
| A man thrown out of a vehicle, red without the vehicle | `thrown.py` `c2men.py` | his outline by hand on a few frames, the rest between them |
| A wave of light runs over the real surfaces, the world turns white, only the enemy stays red | `kills.py` `pulse.py` `deep.py` `follow.py` `sil.py` `unhud.py` `hud.py` `looks.py` | no camera needed, one depth map per second frame |
| The same white world without buttons and minimap | `ground`, `melt`, `grain` in `kills.py` | light and depth are stretched under the panels like a skin, the grain comes from the nearest clean ground |
| An enemy on a crest whose slope lies under the interface | `hill` in `kills.py` | only the crest stays real, below it smooth snow with a soft edge; the skyline is read from the sky and carried on behind panels. Copied texture looked like tiles |
| A red figure whose automatic outline tears | `outline` in `kills.py`, `mask6.py` | rough areas by hand on every second frame clean the outlines, the shapes in between are blended by distance |
| Night turns into dawn at the kill | `dawn` in `kills.py` | |
| The day ends at the last kill: a huge pale sun on the skyline behind the enemy | `dusk`, `warning` in `kills.py` | the sun hangs on the tracked point of the enemy; thin branches must stay in front of the sky |
| Back up to the map with the closing words on the sea, the last frame meets the first | `outro.py` `relabel.py` | `relabel.py` changes names or words on finished map pictures in 3 s a frame instead of rendering the flight again |
| A caption that the recording blurs or cuts short | `cap7.py` `capfix.py`, `label7` in `asm.py` | letters averaged over several frames, laid over the effect |
| A caption smeared over the minimap | `caps12.py`, `caption` in `asm.py` | the same words set again with the game's own letters from later captions |
| Shots and hits of the game on their frames over the song | `sound.py` | |

`film.py` is the cut (film frame to source frame, slow motion), `asm.py` turns a film frame into the finished picture and renders pieces of 36 frames. Models that are not in `setup.sh` go to `projects/<name>/lab/`: `models3d/Soldier.glb` (three.js examples), EfficientSAM (`seg/`), Real-ESRGAN for ncnn (`esr/`).

Order that saves the most time: cut table and sound first, then one still per effect at half size, then the long 3D renders in the background, then all pieces, then `studio.qa` and the critic.

## `tree_film/`: a New Year film of 77 s, 10 kills

The creator rejected this film: cheap and laggy. Take tools from it (turning joins, cameras of the kills, sky, words), not the idea, the slow motion after the kills or the relit walls.

A dark fir tree lights up with the melody, one fight hangs in every glass ball. The camera flies into a ball, the fight comes alive on the whole screen, on the kill evening and snow run out from the enemy and a garland on the real wall writes the countdown. At the end the camera flies out again and the whole tree is full of kills. Copy the folder to `projects/<name>/`, replace `ny27` with that name, put fonts and a virtual environment with Blender (`bpy`) into `projects/<name>/lab/`, the nick into `NICK` (`words.py` has five bulb letters only: draw the ones you need).

| What you see | Files | Notes |
|---|---|---|
| Film clock: which source frame stands where, kills on beats, speed only on the joins | `tl.py` `film.py` `mid.py` | everything else reads it |
| Joins without effects: a turn of the recorded camera with an open shutter, a door into a door, a window, a hard cut | `smear.py` `pan.py` `joins.py` `cuts.py` | the shutter is real source frames averaged; the interface stays sharp. Viewers disliked flying petals and flashes |
| Interface taken out of the recording, feed line and caption put back on top | `hud.py` `unhud.py` `tidy.py` `clean.py` `cap.py` `bar.py` `crit.py` | `bar.py` takes flat things of the game off again: a flashing banner, the dark line of another player over the creator's own |
| Camera of every kill in metres, from a wall and a floor | `places.py` `track.py` `wallfix.py` `wall5.py` `lensfit.py` | four corners of a door or a window whose size is known are enough |
| Evening, snow on the ground, northern lights, falling snow, garlands and numbers that light the real wall | `night.py` `fx.py` `kills.py` `lit.py` `depth.py` `sky.py` | 3 to 4 s a frame on one core |
| The creator and the man who was hit stay free of snow | `own.py` `guard.py` `guard1.py` `guardmed.py` `man5.py` | outlines on key frames, blended between |
| Fir tree with needles, snow, balls, garlands | `fir.py` `bake.py` `tree.py` `dev.py` `oidn.py` | Blender, light sets rendered apart, so the melody can play them later |
| Flights into and out of the balls, glass with the fights inside, 2027 | `paths.py` `strokes.py` `num.py` `comp.py` `last.py` | keys rendered, RIFE between them. RIFE tears thin rows of bulbs apart where the camera is fast: `digits()` takes the number out, lets RIFE do the rest and lays the number back by its plane |
| Closing words, the nick in coloured bulbs | `words.py` `strokes.py` | |
| Song, shots, one jump of the song hidden on a bar | `songmap.py` `kicks.py` `sound.py` | |
| Pieces of one beat and the finished file | `asm.py` | a correction costs one piece |
| Checks: light that jumps, bulbs that vanish | `flick2.py` `flick.py` `flmap.py` `lamps.py` `fcheck.py` `smoothness.py` | run them on every lit scene before the film is put together; `fcheck.py` looks for single frames that stick out of the finished file, `smoothness.py` prints how far the picture moves per frame after a retime |

What cost the most time: where the depth map drifts, bulbs hung on a wall vanish and snow gets a ragged edge. Give the renderer the measured wall with its windows (`holes`), the measured floor (`deck`), and beyond 5 m take the ground from the horizon and the colour, not from the depth (`white5` in `kills.py`).

## Ideas shown as pictures

`ideas/` holds the scripts of single pictures that sell an idea before anything is filmed. They read the finished film and the baked island, take 5 s to 4 min each, and use the folder `projects/ideas03`.

| Picture | Files |
|---|---|
| A white gallery under a glass roof, every kill an oil painting in a gold frame | `oil.py` (brush strokes along the shapes, with relief), `plates.py` (frames without interface), `hall.py` (Blender) |
| The bullet's golden trail writes the nick over the whole island | `sign.py`, a one-line script font, the nick from `NICK` |
| New Year: salvos over the island at night, the last one writes the year | `salute.py` |

## `sunset_film/`: an atmospheric film of 64 s, 10 kills

The last sunset of the year: the recording stays as it is, interface included, at its own speed. Only light and colour change. With every kill a wave of light runs over the real surfaces from the enemy and it is one step later in the evening: gold, pink, violet, blue, moonlit night, then a warm dawn. A little hoarfrost lies on the lit blades of grass and leaves, found by their own hue (a whole grey meadow looked flat and cheap), the grey sky becomes an evening sky with a sun that stands still while the camera turns, the shutter is open on the camera's own turns. Words are solid 3D letters that stand in the place: in the yard during the parachute jump and on a hill of the real island at the end.

The first version was called dark and hard to see: the phone recording is HDR and had been read as plain video, tints took light away, haze, a long shutter, a vignette and falling snow lay on top. What is here is the second look: as light as the recording or lighter, short shutter, sharp, colours of the evening kept.

Copy the folder to `projects/<name>/at/`, replace `ny27` with that name, put the folder with fonts and baked maps into `LAB`, the nick into `NICK`.

| What you see | Files | Notes |
|---|---|---|
| Cut | `clock.py` | film frame -> source frame; kills on beats by the in-point, two stretches 1.3 % longer |
| Look | `at.py` (`paint`, `rime`, `skyof`, `far`) | palette per step of the evening, wave by depth maps, frost by hue and a little more of it with every kill (`RIME`), sky found by brightness and hue and grown over lens reflections; scene table `SC` says where a sky exists at all |
| Bright and clear in any light | `bright.py`, `punch.py`, `banner.py`, `OPEN` in `at.py` | HDR recording turned into a normal picture, tints divided by their own luminance, dark places lifted by the large light only (guided filter) with the texture kept on top, sharpening that leaves the interface alone; `punch.py` measures the black point against the recording and writes the curves that `asm2.py` lays over the whole film; `banner.py` takes the game's own pink banner back to red in finished pieces |
| Light that runs from the enemy without trembling | `steady.py`, `far` in `at.py` | every depth map has its own scale: neighbouring maps are compared after the camera's shift, three are averaged. The front lights a surface in three frames and fades behind it over fifteen; a narrow front blinks on walls close to the camera |
| A version for a song added in the app | `short.py` | `DROP` names the frames that go: under 60 s, kills still on the beat, game's sound only with 24 ms fades at the joins |
| Kill feed and captions on any ground | `feed`, `caption` in `at.py`, `cap7.py`, `cap10.py` | the dark plate of a feed line is darkened further instead of being frosted; a caption covered by another player's is put together again from its own later letters |
| Camera of the turns, sun and clouds in place | `skytrk.py`, `compass.py`, `camfix.py` | the game's own compass strip corrects the drift of the tracked camera |
| Shutter | `at.py` (`plate`, `shutter`) | average along optical flow; standing things (interface, captions) neither smear nor are smeared over |
| Camera of the jump | `pose.py`, `place.py`, `tri.py`, `pnp.py` | two straight directions of a building give pitch and heading, then points on the ground, then roofs |
| Letters in the yard | `letters.py`, `sign.py`, `canopy.py`, `huda.py` | extruded font outlines with snow on the edges, hidden by the parachute and by the buttons |
| Winter island and sunrise | `hill.py`, `dawn.py`, `sky.py`, `thanks.py` | needs the maps from `setup.sh erangel` and `studio.world bake`; `thanks.py` moves the last words in finished pieces; `morning.py` gives finished pieces more light without a new render (tone curve turned round, snow in one calm colour, letters kept red) |
| Sound | `sound2.py`, `ammo.py` | game sound runs without a break on the film's clock, song 1.5 dB above the shots. `ammo.py` compares shots with the ammo counter: this recorder is 40 ms late all the time, one shift cures it. No shot is moved or doubled, the one nearest to the kill gets a little louder |
| Checks | `glit.py`, `jump.py`, `sync.py`, `full.py`, `pv.py`, `srcs.py` | odd and repeated frames, light jumps that the recording does not have, shots against muzzle flashes |

Render in pieces of one beat (40 frames at 90 BPM), four workers take about 15 minutes for the whole film.
