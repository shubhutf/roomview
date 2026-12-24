# Decisions

What was chosen, what else was on the table, and how it turned out.

## 1. Who is this for, and what decides if it works?

The renter in Delhi, not the owner uploading the video. Their question is not "what does it look like in 3D" but **"can I rule this room in or out without travelling?"** Three things follow:

- Sizes in feet come first on the screen, and the error is stated next to them.
- "Will my bed fit?" is a button, because that is what people do with the number.
- The page ends with what to confirm on the visit, and marks what the video never showed.

## 2. How to get a 3D room with real feet from one phone video

| Option | For | Against |
|---|---|---|
| Ask Claude to estimate sizes from frames | An afternoon's work | The numbers are guesses, and there is no real 3D room |
| Stitch a 360° panorama | Swiping looks great | No depth, so nothing can be measured |
| Gaussian splatting | The most realistic result | Needs a strong graphics card, has no real-world scale, and is hard to measure in |
| Phone LiDAR | Accurate | Only some iPhones have it, and the brief is one ordinary video |
| **Depth network + geometry + Claude for scale** | Runs on a laptop, walls are real planes, every number can be traced | Less pretty than splatting, small holes behind furniture |

**Result:** proportions within 1% in four of six scanned test rooms and within 3% in the other two, on a laptop with no graphics card.

Splatting could later sit on top of this for looks, on a free Kaggle GPU for example, with sizes still coming from here.

## 3. What Claude does, and what it does not

**Geometry measures, Claude judges.** Claude is good at "that is a floor tile, those are usually 2 ft" and unreliable at "that wall is 11 ft". So it only gets tools: point at two ends of a known object, pick another wall, mark a window. It never types a room size.

**Result:** the depth network alone made rooms up to 13% too small. One known object, picked outside the app, brought the worst room to 3%. See [eval/RESULTS.md](eval/RESULTS.md).

## 4. When the rulers disagree

First version: average them and drop the odd one out. In testing this kept a wrong ruler (an unusually tall door) and dropped the right one (ceiling tiles). Now two that disagree raise a warning and widen the stated error, and only a third can outvote one of them.

Then a real room, checked with a tape, came out 5 to 9% too big while claiming 2%. The rulers agreed with each other but came from too few frames. Now the same tiles are measured in at least 4 frames, and the page states an error meant to hold 9 times out of 10. A wide honest number is more use to the renter than a narrow wrong one.

## 5. A tape measure beats everything

One optional field on the upload page. If the owner measures a single wall, it sets the scale of the whole room, and a taped wall is always shown at exactly its taped size. It is the cheapest accuracy available, so it is offered, but not required.

## 6. Which depth model

Depth Anything 3, the Base and Metric-Large versions. Both are Apache 2.0, so a company can use them. The weights of the larger DA3 models, MoGe and MapAnything's default are non-commercial, so they were ruled out before testing.

## 7. Do not trust the network's cameras

It worked on clean test videos and fell apart on the first real phone video: three copies of the same wall. Options were a better (non-commercial) network, a classic tool such as COLMAP (another program to install, and it struggles with blank walls), or correcting what we have. We correct: match details between frames, move the cameras until they agree, then line up the flat walls, and solve one zoom for the whole video.

**Result:** mismatch between frames went from 44 pixels to 1 on the phone video. The cost is about a minute more, and one test room got slightly worse (shape error from under 1% to 2%).

## 8. Ceiling fans get their own treatment

Averaging all frames makes walls smooth, but it tore the fan in a real bedroom to pieces: its blades are thinner than the 3 cm grid. Nearly every Indian room has a fan, so it is now taken from the one frame that saw it best and laid level, as fans are. Other thin things, such as table legs, could be handled the same way, but that is not proven yet, so they are left as they were.

## 9. Claude through the Messages API, on our own server

Anthropic can also host the agent (Managed Agents). Here all the tools work on data that is already in memory on this machine, and it should run by pasting one key, so the loop runs locally.

## 10. One HTML file as the result

Not an app and not an account. A link or a file that opens in any phone browser, works offline and can be forwarded on WhatsApp, which is how rooms are already shared.

## 11. Do not make things up

Parts that were not filmed are striped, not filled in. A bed that fits by less than our own error says "too close to be sure". A renter who travels because of a wrong number will not trust the next listing.

## What I would do next

1. Film 10 real flats with a tape measure alongside, to replace test scans with real phone videos.
2. Tell the person filming what is missing ("you did not show the ceiling") while they are still in the room.
3. Handle L-shaped rooms and join several rooms into a flat.
