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

## Ideas shown as pictures

`ideas/` holds the scripts of single pictures that sell an idea before anything is filmed. They read the finished film and the baked island, take 5 s to 4 min each, and use the folder `projects/ideas03`.

| Picture | Files |
|---|---|
| A white gallery under a glass roof, every kill an oil painting in a gold frame | `oil.py` (brush strokes along the shapes, with relief), `plates.py` (frames without interface), `hall.py` (Blender) |
| The bullet's golden trail writes the nick over the whole island | `sign.py`, a one-line script font, the nick from `NICK` |
| New Year: salvos over the island at night, the last one writes the year | `salute.py` |
