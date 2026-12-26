# How accurate is it?

Last tested on 25 December 2026 on six furnished rooms from the [Replica](https://github.com/facebookresearch/Replica-Dataset) dataset. They were laser-scanned, so the true size is known to about a centimetre. Each room was turned into a video and run through the app; the scan was used only to score the result.

## 1. Before Claude does anything

| Room | True size (ft) | Measured (ft) | Size error | Shape error |
|---|---|---|---|---|
| room0, living room | 15.1 × 25.3 × 9.0 | 14.4 × 24.1 × 8.5 | -5% | under 1% |
| room1, bedroom | 11.0 × 20.0 × 8.9 | 9.4 × 17.2 × 7.9 | -11 to -15% | up to 2.3% |
| room2, dining room | 12.6 × 19.1 × 8.9 | 10.8 × 16.3 × 7.6 | -14% | under 1% |
| office3, meeting room | 15.6 × 26.1 × 8.8 | 15.2 × 25.5 × 8.6 | -2% | under 1% |
| office2, meeting room | 12.7 × 23.6 × 8.9 | 11.2 × 20.6 × 7.8 | -12% | under 1% |
| office0, dark, painted walls | 12.9 × 15.1 × 9.4 | 11.5 × 13.5 × 8.3 | -11% | under 1% |

*Size error* is the plain difference. *Shape error* is what remains if the overall scale were perfect.

What this says:

- **The shape is right.** Walls and proportions were within 1% in five rooms of six, and within 2.3% in the other.
- **The scale is not.** The depth network made these rooms 2 to 15% too small. This is the error Claude or a tape measure is there to fix.

### What lining up the frames changed

The first version trusted the network's camera positions and lens. The first real phone video showed that is not good enough (section 4), so a step was added that corrects both, and later improved: frames that follow each other are lined up first, and photos are matched again laid flat on the walls. On these six rooms:

| | Shape error at first | lined up | now | Camera path error, lined up | now |
|---|---|---|---|---|---|
| office0 | up to 4% | under 1% | under 1% | 3.0 cm | 2.4 cm |
| office2 | up to 5% | up to 3% | under 1% | 4.1 cm | 3.2 cm |
| room1 | under 1% | up to 2% | up to 2.3% | 6.2 cm | 2.6 cm |
| room0 | under 1% | under 1% | under 1% | 1.8 cm | 1.3 cm |
| room2 | under 1% | under 1% | under 1% | 2.4 cm | 2.2 cm |
| office3 | under 1% | under 1% | under 1% | 2.8 cm | 2.2 cm |

It is not better everywhere: the untouched size of room2 went from -9% to -14% and that of office3 from 0 to -2%, because choosing other frames changes the network's guess of the scale. Room1 is still the odd one out.

The ceiling-height correction did not switch on in any of the six rooms, so they show that it does no harm, not that it helps.

## 2. After using things of known size

(Sections 2 and 3 were measured with an early version, before the frame-alignment step was added.)

| Room | Ruler used | Before | After | App's own claim |
|---|---|---|---|---|
| office0 | 4 ceiling tiles (8 ft) | -15% | -3% | within 6% |
| room1 | light panel (2 × 4 ft) and door (7 ft) | -10% | +4% | within 4% |

**Read this table with care.** There was no API credit to run the Claude agent, so these rulers were picked outside the app with the same tools the agent has, with the true sizes already known. It shows that the method works. It does not show how well the agent picks rulers on its own.

Two lessons went back into the code:

- office0's door is about 9 ft tall. Assuming a normal 7 ft door would have made the room *smaller*. So one ruler is never enough: when two disagree the agent is told to find a third, and until then the stated uncertainty grows.
- The light panel in room1 sits close above the camera and over-corrected by 10%, while the door across the room was right within 1%. Close objects and several edges of the same object now count for less.

## 3. With one wall measured by tape

room2 was run again with its true length typed in, as an owner with a tape measure would do (`--depth 19.1`). The other two sizes were not given.

| | Width | Length | Height |
|---|---|---|---|
| True | 12.6 ft | 19.1 ft | 8.9 ft |
| App | 12.6 ft | 19.1 ft (given) | 8.9 ft |

## 4. A real room, filmed on a phone

A bedroom, 88 seconds on an iPhone 15 held upright, with normal hand shake. Processed without knowing its size.

The first try failed: the same wall was drawn three times, because the network's camera positions were off by a few degrees. It had also guessed a different zoom across and up, 20% apart, which no phone has. The floor tiles gave that away: they measured 2.0 ft one way and 2.27 ft the other.

| | First version | Now |
|---|---|---|
| The same detail seen in two frames lands apart by | 44 pixels | 1 pixel |
| Floor tile, both directions | 2.00 × 2.27 ft | 2.08 × 2.10 ft |

The size was estimated first, written down, and only then compared with a tape measure:

| | Width | Length | Height | Claimed |
|---|---|---|---|---|
| Tape | 12.0 ft (365 cm) | 12.2 ft (373 cm) | 10.3 ft (313 cm) | |
| First estimate, before seeing the tape | 12.6 (+5%) | 13.4 (+9%) | 10.8 (+5%) | within 2% |
| After the fixes below, without tape | 12.0 (+0.4%) | 12.2 (-0.1%) | 10.7 (+4%) | not worked out again |
| With the three taped sizes typed in | 12.0 | 12.2 | 10.3 | within 2% |

A beam runs along the walls below the ceiling. The first height given, 303 cm, was to the top of that beam, and the room was compared with it by mistake. Measured again to the ceiling, the height is 313 cm. In the taped room the doors, 210 cm by hand, come out at 204 to 211 cm, so single objects can still be about 3% off.

**The first estimate was wrong, and too sure of itself.** Why:

- It used floor tiles from only two frames. The same 600 mm tile measures between 1.99 and 2.39 ft depending on the frame, and those two were at the low end, which makes the room too big.
- The tile size itself was right. Measured by hand afterwards, the tiles are 60 × 60 cm, as assumed.
- The two doors were assumed to be 7 ft (213 cm) tall. Measured by hand afterwards, a door is 210 cm, so that guess was only 1% off.
- The stated error ignored that each wall can be off by itself, and was a "2 times in 3" figure.

What changed: tiles are measured in at least 4 frames, doors count for little, each frame is trusted less, and the page now states an error meant to hold 9 times out of 10.

**The third row is not a blind test.** The tape was known by then. The tiles were measured by a script that fits a grid to the joints in six photos of the floor, without using the tape. That script is not part of the app: there, Claude picks the tiles. The blind test is the second room, below.

**The height is the weak spot.** It is 4% too tall, and was 8% before the ceiling-height correction. The likely cause is that the depth network bends each photo a little.

### How well the finished room matches the photos

The finished room is drawn from the place of each of the 48 photos and compared with it (0 = the same, 1 = nothing in common). At the time this number decided if a repair is kept; now each repair is scored only where it changed the picture.

| | Mismatch |
|---|---|
| Before any repair | 0.133 |
| Fan from one photo, wardrobe as one box | 0.123 |

The two repairs were chosen by hand through the tools Claude gets, not by Claude.

### The second room: a blind test

Another bedroom, filmed at night on the same phone (95 s, 47 photos used). The estimate was saved before any tape number was known. Its scale comes from 10 floor-tile measurements in 6 photos, assuming 60 × 60 cm tiles.

| | Width | Length | Height | The app claimed |
|---|---|---|---|---|
| Tape | 360 cm | 332 cm | 303 cm | |
| Blind | 363 (+0.8%) | 327 (-1.5%) | 296 (-2.3%) | within 7% |
| Later version, tape known but not used | 348 (-3.3%) | 318 (-4.2%) | 304 (+0.3%) | within 7% |

- **The ceiling-height correction made the blind height worse.** Without it the height would have been 305 cm (+0.7%). In the later version the photos no longer ask for a correction, so none is applied.
- **The later version looks better but measures the walls worse.** It fixes three ceiling photos that were turned by about 12 degrees. The zoom it solves for changed by 3% along the way. It was kept because the picture fits the photos better, and it was not tuned to the tape afterwards. The honest reading is that sizes without a tape move by 3 to 4% with small changes.
- The tiles, the marked items and the repairs were picked by hand through the app's tools, not by Claude.

This room also broke things that the first one never did. Each was fixed in general, not for this room:

| Fault | Fix |
|---|---|
| Four photos of plain ceiling were loose, three of them 1 to 1.5 m off and turned by 57 to 80 degrees | A photo that shares no details with the rest is placed again from the 3D points of another photo |
| One of these and two more were still 0.7 m too far left | A small loose group slides along the ceiling to where its border lines fit |
| The window was marked on the door wall, because the video starts outside the door | Walls seen from behind are ignored |
| Fan blades melted into the ceiling | They are cut out of the photo by colour when depth does not show them |

| Mismatch with the photos | |
|---|---|
| Before the fixes | 0.176 |
| After the fixes | 0.144 |
| Fan from one photo, cupboard and wardrobe as boxes | 0.137 |

The step that moves photos leaves the first bedroom untouched. The six scanned rooms were not run in full again with this version. The part that places single photos again was tried on all of them and moved nothing.

### Gaussian splatting on the same video

Trained for 28 minutes on the laptop's own graphics chip. 6 frames were kept back and then compared with what the splat shows there:

| Frame | 1 | 9 | 17 | 25 | 33 | 41 | Mean |
|---|---|---|---|---|---|---|---|
| PSNR in dB, higher is better | 9.3 | 18.0 | 20.9 | 22.0 | 16.7 | 16.5 | 17.2 |

Our model used these 6 frames, so the two cannot be ranked by this number. By eye, the splat was sharper close to where the phone was, and smeared across the ceiling, on a plain wall and near the entrance.

## 5. Not tested

- The corrected repair check with a real API key. The agent has had one real run (see the README), before that correction. The tests use a stand-in for the API (`tests/test_agent.py`, `tests/test_repair.py`).
- Bare rooms with blank walls, rooms with big mirrors, and rooms that are not rectangular. Expect these to be worse. An L-shaped room comes out as a rectangle.
- More than one real phone video. The Replica videos are computer-rendered, so they have no motion blur or shaky hands.

## Repeat it

Replica is free for research use only and is not included here.

```bash
python -m roomview analyse <replica>/room0/video.mp4 --out <results>/room0
python eval/replica.py <replica> <results>
```
