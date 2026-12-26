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
| Ask Claude to estimate sizes from frames | An afternoon's work, and often close (tried, see section 3) | Only a few numbers, weaker when something hides a corner, and no 3D room to look around in |
| Stitch a 360° panorama | Swiping looks great | No depth, so nothing can be measured |
| Gaussian splatting (tried, see section 12) | The most realistic close to where the camera was | Smears and torn pieces elsewhere, no real-world scale, and hard to measure in |
| Phone LiDAR | Accurate | Only some iPhones have it, and the brief is one ordinary video |
| **Depth network + geometry + Claude for scale** | Runs on a laptop, walls are real planes, every number can be traced | Less pretty than splatting, small holes behind furniture |

**Result:** proportions within 1% in five of six scanned test rooms and within 2.3% in the other, on a laptop with no graphics card.

Splatting could later sit on top of this for looks, with sizes still coming from here.

## 3. What Claude does, and what it does not

**Geometry measures, Claude judges.** Claude knows "that is a floor tile, those are usually 2 ft". So it gets tools: point at two ends of a known object, pick another wall, mark a window. It never types a room size, so every number on the page can be traced back to points in the video.

**Result:** the depth network alone made rooms up to 15% too small. One known object, picked outside the app, brought the worst room to 3%. See [eval/RESULTS.md](eval/RESULTS.md).

**Could plain Claude do the same?** I expected its sizes to be poor, so I tested it: 15 photos of each real bedroom in a new Claude chat, asking for the sizes and nothing else.

| | Wall 1 | Wall 2 | Height |
|---|---|---|---|
| **First room**, tape | 365 cm | 373 cm | 313 cm |
| Plain Claude | 365 (0%) | 385 (+3%) | 310 (-1%) |
| This app, first try before the tape | +5% | +9% | +5% |
| **Second room**, tape | 360 cm | 332 cm | 303 cm |
| Plain Claude | 330 (-8%) | 340 (+2%) | 305 (+1%) |
| This app, blind | +1% | -2% | -2% |
| This app, later version, tape not used | -3% | -4% | 0% |
| This app, current version, tape not used | +4% | -4% | 0% |

- **For a rough size, plain Claude is often enough.** It beat the first version of this app in the first room.
- **It got worse when part of the room was hidden.** The second room is messier, and a cupboard hides one end of the window wall. Claude assumed the window was centred, came out 30 cm short, and made the longer wall the shorter one. It named that hidden end as its main doubt. This is one case, so it is a likely weakness, not a proven one.
- **It is not a like-for-like race.** One chat per room, 15 photos against the app's 47 or 48, and the floor tiles for the app were picked by hand through its tools. Two rooms cannot say which one measures better.

So the reason for this app is not that it guesses better. The renter can look around, measure between any two points and try their own bed, and one taped wall sets the scale of everything.

## 4. When the rulers disagree

First version: average them and drop the odd one out. In testing this kept a wrong ruler (an unusually tall door) and dropped the right one (ceiling tiles). Now two that disagree raise a warning and widen the stated error, and only a third can outvote one of them.

Then a real room, checked with a tape, came out 5 to 9% too big while claiming 2%. The rulers agreed with each other but came from too few frames. Now the same tiles are measured in at least 4 frames, and the page states an error meant to hold 9 times out of 10. A wide honest number is more use to the renter than a narrow wrong one.

## 5. A tape measure beats everything

One optional field on the upload page. If the owner measures a single wall, it sets the scale of the whole room, and a taped wall is always shown at exactly its taped size. It is the cheapest accuracy available, so it is offered, but not required.

## 6. Which depth model

Depth Anything 3, the Base and Metric-Large versions. Both are Apache 2.0, so a company can use them. The weights of the larger DA3 models, MoGe and MapAnything's default are non-commercial, so they were ruled out before testing.

## 7. Do not trust the network's cameras

It worked on clean test videos and fell apart on the first real phone video: three copies of the same wall. Options were a better (non-commercial) network, a classic tool such as COLMAP (another program to install, and it struggles with blank walls), or correcting what we have. We correct: match details between frames, move the cameras until they agree, then line up the flat walls, and solve one zoom for the whole video.

**Result:** mismatch between frames went from 44 pixels to 1 on the phone video. The cost is about two minutes more, and one test room got slightly worse (shape error from under 1% to 2.3%).

The frames are also chosen with this in mind: up to 48, by how far the camera moved, so that neighbours always overlap. Neighbours are lined up first, helped by details followed through the video between them, and only then frames that are far apart. Without that order, repeating patterns such as the ceiling border and the wallpaper pulled the wrong photos together. Last, each photo is laid flat on the wall it shows and matched again there, which links photos taken from very different angles.

**Later: follow the video when the network loses the thread.** On some videos the network turned photos the wrong way, by 38 degrees for the middle photo of the worst one, and matching could not recover from that. Now every photo is also linked to the next one through the video between them. If those links clearly contradict the network, its cameras are dropped and the walk is built from the links, squared to the walls of the room.

Close-ups of a plain ceiling share almost no details with other photos, so nothing holds them in place. In the second real room six of them ended up in the wrong spot. Such a photo is now placed again from the 3D points of one that is placed well, and a small loose group may slide along the ceiling until its border lines fit. Both need clear agreement, or nothing is moved.

One thing is left. The depth network bends each photo slightly, so no camera position makes both its walls and its ceiling fit. For the *picture* only, each photo may slide up to a few centimetres along a wall until it meets its neighbours. Sizes are never taken from that step.

The same disagreement does tell something about the ceiling height: if the ceiling is assumed too far up, two photos taken 3 m apart put the same rosette in two places. When enough photos agree on a better height, the measurement uses it. In the first real bedroom that cut the height error from 8% to 4%. In the second it did harm in the blind test: 2.3% too low instead of 0.7% too high. It stays, because it helped more than it hurt, but two rooms are too few to be sure. In rooms where the photos do not clearly say so, nothing is changed.

## 8. Ceiling fans get their own treatment

Averaging all frames makes walls smooth, but it tore the fan in a real bedroom to pieces: its blades are thinner than the 3 cm grid. Nearly every Indian room has a fan, so it is now taken from the one frame that saw it best and laid level, as fans are. The ceiling behind it is painted from photos where the fan is not in the way; a spot it hides in every photo gets the colour of the ceiling beside it. If the depth shows only the motor, as in the second room, the blades are cut out of the photo by their colour. Other thin things, such as table legs, could be handled the same way, but that is not proven yet, so they are left as they were.

## 9. Claude through the Messages API, on our own server

Anthropic can also host the agent (Managed Agents). Here all the tools work on data that is already in memory on this machine, and it should run by pasting one key, so the loop runs locally.

## 10. One HTML file as the result

Not an app and not an account. A link or a file that opens in any phone browser, works offline and can be forwarded on WhatsApp, which is how rooms are already shared.

## 11. Do not make things up

Parts that were not filmed are striped, not filled in. A bed that fits by less than our own error says "too close to be sure". A renter who travels because of a wrong number will not trust the next listing.

## 12. Gaussian splatting: tried, not used

It gives the most realistic views, so it was trained on the same bedroom video to see for ourselves, with [Brush](https://github.com/ArthurBrussee/brush), which runs on an ordinary laptop chip. It used the camera positions from section 7. 42 frames were used for training and 6 were kept back as a test.

- **Good:** floor, doors and wallpaper are very sharp close to where the phone was.
- **Bad:** grey smears and torn pieces wherever the phone moved quickly or looked only once: across the ceiling, on a plain wall, near the entrance. The 6 test views scored 9 to 22 dB, 17 on average. A good splat of a room usually scores above 25.
- **Size:** 46 MB, against about 12 MB for our whole page, which is a lot on mobile data.
- **Feet:** none by itself. It has no walls, only a cloud of coloured blobs, so sizes would still have to come from our geometry.

One slow walk with the camera seeing everything twice would suit it better, but owners will not film like that. A smear is also worse here than a rough edge: a renter cannot tell whether it is damp on the wall or a fault in the model. The test used an earlier version of our camera positions, so a new try would do somewhat better.

## 13. Claude checks the finished room

The first full rooms had faults that anyone sees at a glance: two fans where there is one, a wardrobe in pieces. The geometry code cannot know that is wrong. Claude can.

So after the room is built, it is drawn from the same spots as the photos, and Claude gets pairs of pictures: photo left, model right. It can order four repairs: take the fan from one named photo, make a boxy thing such as a wardrobe one clean box, leave out a bad photo, or paint from a better one. The room is rebuilt and checked again, at most 4 times.

**Claude proposes, a measurement decides.** After every round the drawn room is compared with all photos, and a repair that does not make it at least 0.3% better is undone. A box is refused if the photos show empty space where it would stand, because a tidy wardrobe that is not there would be worse than a broken one. If anything fails, the last checked room is used.

## 14. Real sizes without a tape: count the tiles, stand a book by the wall

A tape beats everything (section 5), but often nobody will use one. Two other ways to get real sizes, tested by filming the first bedroom again:

1. **Count the floor tiles.** Film a clear row from wall to wall: whole tiles x 60.5 cm (gap included), plus the cut piece at each end. Only the cut pieces have to be judged, not a whole 4 m wall.
2. **Something of known size.** A book, 25 x 18.7 cm, standing on the window ledge.

To keep it fair, the app built the room from the new video with no sizes given, and a separate Claude got only the video photos, the tile size and the book size. It wrote its answer down before anything was compared with the tape.

| | Window wall | Painting wall | Height |
|---|---|---|---|
| **Tape** | 365 cm | 373 cm | 313 cm |
| App alone, no known size | 358 (-2%) | 380 (+2%) | 341 (+9%) |
| **Tiles counted** | 360 (-1.4%) | 366.5 (-1.7%) | 309.5 (-1.1%) |
| **Book, from its height** | 370 (+1.4%) | 376 (+0.8%) | 318 (+1.6%) |
| Book, from its width (corrected later) | 370 (+1.4%) | 377 (+1.0%) | 318 (+1.6%) |

- **Both ways came within 2%.** The biggest gain is the height, which was 9% off.
- **It caught a wrong input.** The book's width was first given as 19.7 cm. Claude reported that this did not match the 25 cm height and that the cover looked about 18.7 cm wide. Measured again, it was 18.7. The width row was worked out again after that, so it is not blind.
- **It was too sure of itself.** It stated +/-3 cm for the walls and was 5 and 6.5 cm off. The tile spacing is also "about 60.5", not measured with a tape.
- **The height is not a tile count.** The tiles served as the ruler for the photos of the wall.
- **It was done outside the app**, and it is one room with an easy, clear floor.

**Decision:** build both into the app, as optional boxes on the upload page.

**Now built.** The code counts the tiles by itself, without Claude. For the book, Claude points at it and at the wall, and the code works out the height. On the same video the app now gives 364.9 x 368.4 x 316.1 cm (0%, -1.2%, +1.0%). What that does not prove:

- **It is not a blind test.** The tape sizes were known while this was built. The blind numbers are the ones in the table.
- **Claude has not placed the book points yet.** They were placed by hand, because there was no API key. The book's two edges gave 324 and 309 cm, and 316 is their average, so the height can be about 3% off.
- **It needs the tiles at both walls.** They no longer have to be in one unbroken row: rows that share no tile are joined by where the cameras stood.

**Four videos of that room, by the app alone.** Only the tile size was typed in: no tape, no book, no Claude, nothing moved by hand. Tape: 365 x 373 x 313 cm.

| Video | Width | Length | Height | Tiles counted |
|---|---|---|---|---|
| 1 | 355 (-3%) | 369 (-1%) | 327 (+4%) | none, the count was refused |
| 2 | 362 (-1%) | 369 (-1%) | 336 (+7%) | width and length |
| 3 | 358 (-2%) | 371 (-1%) | 329 (+5%) | width |
| 4 | 374 (+3%) | 374 (0%) | 329 (+5%) | width and length |

- **The code before this got video 3 badly wrong:** 314 cm wide, 14% too small, because it missed a tile.
- **Refusing a count came from a failure.** On video 1 the new code first gave 338 cm, because one badly placed photo decided where a wall was. Now all photos must show a tile of about the same size, and the count must fit that size. The tape was known when this was added.
- **The height is still too tall.** Few photos show the floor and the ceiling together, and tiles say nothing about height. That needs a tape or the book.
- **Square tiles only.**

## What I would do next

1. Film 10 real flats with a tape measure alongside, to replace test scans with real phone videos, and compare the app with plain Claude on each.
2. Tell the person filming what is missing ("you did not show the ceiling") while they are still in the room.
3. Handle L-shaped rooms and join several rooms into a flat.
4. Test the tile count and the known object (section 14) on more rooms, with the tape sizes kept secret, and on rooms where furniture hides part of the row.
