# Recipes: scenes that worked, to copy and change

`kill_film/` is the code of a 70 s film: 13 kills of one recording, every kill on a beat, every transition a scene of its own. It holds no footage, no maps and no names. To use it, copy the folder to `projects/<name>/`, replace `film02` with that name in the paths, put the recording and the song in place (`film.py`, `sound.py` name them) and rewrite the cut table in `film.py`. The nick and its font come from the environment (`NICK`, `NICKFONT`), so they never get into the repository.

| What you see | Files | Notes |
|---|---|---|
| The fall from the island map onto the creator's car, white 3D world turning into the recording | `site.py` `car.py` `dive.py` `fall.py` `upper.py` `intro.py`, camera of the recording from `track0.py` | Blender (`bpy`), about 15 s a frame on 2 cores at 0.75 size, every second frame by `fillin.py` |
| Flowers and grass grow round the enemy, change colour, burst into petals | `c1.py` `bloomshot.py` `geo.py` `depth.py` `track.py` | needs the camera of the shot (pycolmap); 8 to 30 s a frame |
| Petals that cover the cut between any two shots | `wall.py` | camera space, fits anywhere |
| The golden bullet with the name, over a white field or evening dunes with a huge sun | `ridge.py` `dune.py` `figure.py` `figprep.py`, put into the film by `c3.py` `intro.py` | Blender; check the name on the bullet in a close-up |
| A wave of light runs over the real surfaces, the world turns white, only the enemy stays red | `kills.py` `pulse.py` `deep.py` `follow.py` `sil.py` `unhud.py` `hud.py` `looks.py` | no camera needed, one depth map per second frame |
| Night turns into dawn at the kill | `dawn` in `kills.py` | |
| Back up to the map with a question for the comments, the last frame meets the first | `outro.py` | |
| Shots and hits of the game on their frames over the song | `sound.py` | |

`film.py` is the cut (film frame to source frame, slow motion), `asm.py` turns a film frame into the finished picture and renders pieces of 36 frames. Models that are not in `setup.sh` go to `projects/<name>/lab/`: `models3d/Soldier.glb` (three.js examples), EfficientSAM (`seg/`), Real-ESRGAN for ncnn (`esr/`).

Order that saves the most time: cut table and sound first, then one still per effect at half size, then the long 3D renders in the background, then all pieces, then `studio.qa` and the critic.
