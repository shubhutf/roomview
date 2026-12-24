# How accurate is it?

Tested on 24 December 2026 on six furnished rooms from the [Replica](https://github.com/facebookresearch/Replica-Dataset) dataset. They were laser-scanned, so the true size is known to about a centimetre. Each room was turned into a video and run through the app; the scan was used only to score the result.

## 1. Before Claude does anything

| Room | True size (ft) | Measured (ft) | Size error | Shape error |
|---|---|---|---|---|
| room0, living room | 15.1 × 25.3 × 9.0 | 14.3 × 24.2 × 8.5 | -5% | under 1% |
| room1, bedroom | 11.0 × 20.0 × 8.9 | 9.6 × 17.6 × 8.0 | -12% | up to 2% |
| room2, dining room | 12.6 × 19.1 × 8.9 | 11.4 × 17.4 × 8.1 | -9% | under 1% |
| office3, meeting room | 15.6 × 26.1 × 8.8 | 15.6 × 25.9 × 8.8 | under 1% | under 1% |
| office2, meeting room | 12.7 × 23.6 × 8.9 | 11.0 × 20.2 × 7.3 | -13%, height -18% | up to 3% |
| office0, dark, painted walls | 12.9 × 15.1 × 9.4 | 11.2 × 13.1 × 8.1 | -13% | under 1% |

*Size error* is the plain difference. *Shape error* is what remains if the overall scale were perfect.

What this says:

- **The shape is right.** Walls and proportions were within 1% in four rooms of six, and within 3% in the others.
- **The scale is not.** The depth network made these rooms too small, by up to 13% (18% for one height). This is the error Claude is there to fix.
- **office2's height is a guess**, because the video barely showed the ceiling. The app says "ceiling not filmed" instead of printing a number.

### What lining up the frames changed

The first version trusted the network's camera positions and lens. The first real phone video showed that is not good enough (section 4), so a step was added that corrects both. On these six rooms:

| | Shape error before | after |
|---|---|---|
| office0 | up to 4% | under 1% |
| office2 | up to 5% | up to 3% |
| room1 | under 1% | up to 2% (worse) |
| the other three | under 1% | under 1% |

The camera's true zoom is known here (252 pixels). The step found 251 to 254 in every room, without being told.

## 2. After using things of known size

(Sections 2 and 3 were measured before the frame-alignment step was added.)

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
| After the fixes below, without tape | 12.0 (+1%) | 12.8 (+4%) | 10.3 (+1%) | within 6% |
| With the three taped sizes typed in | 12.0 | 12.2 | 10.3 | within 2% |

A beam runs along the walls below the ceiling. The first height given, 303 cm, was to the top of that beam, and the room was compared with it by mistake. Measured again to the ceiling, the height is 313 cm. The doors, 210 cm by hand, come out at 204 to 211 cm without tape and at 202 to 210 cm in the taped room, so single objects can still be about 4% off.

**The first estimate was wrong, and too sure of itself.** Why:

- It used floor tiles from only two frames. The same 600 mm tile measures between 1.99 and 2.39 ft depending on the frame, and those two were at the low end, which makes the room too big.
- The tile size itself was right. Measured by hand afterwards, the tiles are 60 × 60 cm, as assumed.
- The two doors were assumed to be 7 ft (213 cm) tall. Measured by hand afterwards, a door is 210 cm, so that guess was only 1% off.
- The stated error ignored that each wall can be off by itself, and was a "2 times in 3" figure.

What changed: tiles are measured in at least 4 frames, doors count for little, each frame is trusted less, and the page now states an error meant to hold 9 times out of 10.

**The third row is not a blind test.** Its tile measurements were all taken before the tape was known, but the rules were changed after. A second room is needed to prove them. The rulers were picked outside the app with the same tools, not by the agent.

## 5. Not tested

- The agent with a real API key. The full loop is tested against a stand-in for the API (`tests/test_agent.py`).
- Bare rooms with blank walls, rooms with big mirrors, and rooms that are not rectangular. Expect these to be worse. An L-shaped room comes out as a rectangle.
- More than one real phone video. The Replica videos are computer-rendered, so they have no motion blur or shaky hands.

## Repeat it

Replica is free for research use only and is not included here.

```bash
python -m roomview analyse <replica>/room0/video.mp4 --out <results>/room0
python eval/replica.py <replica> <results>
```
