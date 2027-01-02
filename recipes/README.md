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

## `turn_film/`: a full edit of 50 s, 9 kills, where every kill moves the world

One idea: the world obeys the shots. Nothing is drawn or brought in from outside, every moving picture is put together from frames of the recording, and after a kill the world itself moves, each time in another way: it turns over into the next place, it loses its colours, a wall of the house falls out, the camera drops through the glass of a roof, time stands still, the storm is pushed away and the closing words grow out of a real hill. Four kills between them stay clean. The fights run at the speed of the recording. Sent on 2027-01-02, the creator's verdict is not in yet; the first 7 s alone got "fine for now".

Copy the folder to `projects/<name>/`, replace `edit04` with that name, put the depth model and fonts into `lab/` and `cl/`, the nick into `NICK`. Frame numbers, outlines and places in the scripts belong to that one recording: they show the method and have to be found anew.

| What you see | Files | Notes |
|---|---|---|
| Cut | `edl.py` `film.py` `out.sh` | 64 beats after the first kill, one offset per scene; a made frame in `pc/f/` goes before the recording, so a correction costs only its frames and a quarter of the film |
| Working copies | `base.sh` `k4.py` `k4seq.py` | 1080p in normal colours for the film, single 4K frames wherever the camera comes closer than the recording did |
| The interface as a layer that can lie still over a moving world | `hud4.py` `seethrough.py` `hud3.py` `hud9.py` `layer.py` `msg*.py` `capoff.py` | panels are see-through: picture = scene x T + C. Measured once over many frames, lifted off any frame, laid back over the made picture |
| The world without interface and player | `clean.py` `wash.py` `pm.py` `fillin.py` `fill2.py` `donor.py` `me.py` `me2.py` `him3.py` `himsoft.py` `him9.py` | hidden places come from frames that really show them, the patch search only gets the rest |
| Camera and shape of every place | `track4.py` `track5.py` `track9.py` `place.py` `dense.py` `rot.py` `compass.py` | pycolmap; free view and aiming are two lenses; the player's height gives metres |
| The world turns over, the next fight hangs overhead | `turn.py` `cam.py` `melt.py` `piece.py` | one camera that only turns, so flat pictures are enough and nothing tears |
| The colour leaves the world outwards from the enemy, only blood and red cloth stay | `k6a.py` to `k6w.py` `near.py` `strip54.py` | |
| The wall of the room falls outwards and the country opens | `wallfit.py` `wallgeo.py` `rect.py` `wallmos.py` `walltex.py` `doorfix.py` `roommos.py` `valley.py` `valfill.py` `walls.py` | the wall is one flat picture with real openings, it lands on a beat with the recording's own blast |
| Along an iron roof and through its broken glass into the next fight | `roofplane.py` `rooftex.py` `roofdive.py` `wallclean.py` | half a beat; background from ten recorded frames, each only where it really saw the place |
| Time stands still at an explosion, the camera flies through the sight and round the man who was hit | `st_*.py` `mesh.py` | street, fences, fire, smoke and man are separate surfaces in metres; the free camera stays within about 25 degrees of the recorded view, beyond that missing backs show |
| The storm of the zone is pushed out of the picture | `zone.py` `k9.py` | the violet veil is taken off as a veil, blocks show if it is done per pixel |
| Take-off over the hill, words as solid letters that grow out of it with grass and dust | `hdep.py` `hill.py` `hill2.py` `hill3.py` `layers.py` `endclean.py` `endcam.py` `endpath.py` `signpos.py` `signtime.py` `sign3d.py` `endfilm.py` | triangles by `studio.raster`, 2 to 4 s a frame; Blender was ten times slower for the same picture |
| Song made of the creator's two sounds | `align.py` `form.py` `songcut.py` | the slowed start is found inside the full song, which is then slowed by exactly the same amount |
| Shots and song | `mixfilm.py` | |
| Checks | `strip.py` `killsheet.py` `sheet.py` `diff.py` | every join in steps of two frames, every kill from the finished file |

What cost the most time: holes. A camera that leaves its recorded path needs the ground under every button and behind the player. Look first at how much of a place the recording really shows, and choose the flight so that it stays there. Filling by mirroring is seen at once (it looks like an ink blot), and a cut-out of the player has to come from a frame without a caption over him.

## `one_take_film/`: a full edit of 60 s, 11 fights, where the camera never stops

One idea: a single take. The camera leaves one fight through a real thing of the game and is already in the next: the opponent's eyes, a window, a wreck, a door, the glass of a sight, an arch of a bridge. The interface stays where it is while the world behind it changes. The film opens with the nick as a big sign of light bulbs that stands in the field and lights up on the first beat; the same sign closes it with the last words, its lamps go out and the last frame runs into the first. The lamps come back twice in between: on the arches of a bridge and as the tiles of a floor that light up under the man. The fights run at the speed of the recording. Made on 2027-01-02, the creator's verdict is not in yet.

Copy the folder to `projects/<name>/`, replace `bad05` with that name, take `dep.py` and `mesh.py` from `turn_film/` and `sam.py` from `kill_film/` (folders `edit04` and `film02` in the paths), put fonts, RIFE and the depth model into `lab/`, the nick into `NICK`. Frame numbers and outlines belong to that one recording.

| What you see | Files | Notes |
|---|---|---|
| Cut | `edl.py` `film.py` `out5.sh` `base.sh` `sheet.py` | one offset per scene, kills on beats; a made frame in `f/` goes before the recording, the film is put together from eight parts |
| The same fight from both cameras | `trk2.py` `trk2m.py` `trk2r.py` `duel.py` `pair.py` `both.py` | both recordings solved in one place (pycolmap), the offset between them from the hits |
| From the creator's shoulder to the opponent's | `glide.py` `field.py` `ground.py` `groundtex.py` `gfill.py` `caralign.py` `bcar.py` `cleana.py` `seg.py` `segb.py` | field and cars are surfaces in metres, half a second of flight, then the opponent's live picture |
| The other camera without the overlays of a stream | `his2.py` `crop.py` `hisview.py` `smooth1.py` | the picture is cut to the film's shape; a jump of that player's network is spread over ten frames |
| Whip along a wall, back through a window, hard cut on a beat | `joins.py` `plate.py` `winsr.py` | drawn leaves over the picture looked cheap, one clean cut on the beat was better |
| Through an opening into the next fight | `dive.py` `bunk.py` `capm.py` `foot.py` `hudfoot.py` `hudtc.py` `drv.py` `unbox.py` | one depth map gives the walls, the opening is a polygon, the next scene already runs behind it; feed line and caption stay readable on their places |
| A landing that does not stop | `lead.py` | where the next scene starts at a hard cut there is nothing recorded before it. Its first picture is led in at the speed the recording then goes on with; three frames of standstill read as lag |
| The next place behind a ring of light, into the sight, into the window that was just shot | `wave.py` `scope67.py` `zoom14.py` `run8.py` | `zoom14.py`: four recorded pictures of the same wall, each closer, so the flight never runs out of pixels |
| Arches of a bridge light up towards the horizon, the lamps turn into streaks when the camera takes off | `arch1.py` `brtrk.py` `brz.py` `brl.py` | vanishing point and equal spacing give the geometry, one plane of road gives the camera. Small lamps with a clear core, light only on dark steel and road, interface untouched |
| A tiled floor as lamps under the man | `orient.py` `manh.py` `tilecal.py` `tile2.py` to `tile8.py` `seam9.py` `plan.py` `topmap.py` `cal3.py` `lit2.py` | the camera must sit on the tiles to a pixel: direction from straight lines, place from the pattern, last touch from the dark seams. Light on walls and the man comes from the map of the floor |
| The sign and the closing boards | `sign6.py` `scam.py` `cam1.py` `end.py` `endbg.py` `endmap.py` `ban*.py` `banner.py` | bulbs are geometry, glow and light on the grass are added in the picture; the game's red banner is taken off as a veil |
| Song | `form.py` `songcut.py` `songcheck.py` | the first version opened with the riff and a verse, the chorus came at 0:43: sent back as a badly chosen song. Now it opens on the chorus with its words whole, the breath lies where the man walks through a door, a cymbal falls on kill 6, and the song's own last words end the film as the lamps go out. One jump, a beat before the cymbal. `songcheck.py` prints how far the drums strike from the film's beats |
| Shots and song together | `sndlist.py` `mix6.py` `gameonly6.py` | under a shot only the song's upper half gives way; two fights with a quiet gun are raised on their own, an explosion comes down to the song's level; a second sound file without the song |
| New first frames without a new render | `pre.py` `recut.py` `same.py` | only the first and the last group of pictures are encoded anew, the rest is copied; `same.py` proves that every picture is the right one |
| Shots on their own frames | `lag.py` `shots.py` | this recorder writes the sound 78 ms behind the picture. Three signs agree on it: the hits round every kill, the recoil of single shots, the ammo counter. One shift of the whole game sound cures it; measure it anew for every recording before the mix |
| Checks | `steps.py` `over.py` `fs.py` `kstrip.py` `motion.py` | `steps.py` prints how far every frame moves against the one before: repeats, standstills at a landing and jumps are seen at once. Run it on the joined film before the final encode |
