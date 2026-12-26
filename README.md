# Room view

Upload one video of a room. Get a link where anyone can look around the room in 3D, see its real size in feet, and check if their furniture fits.

It is built for someone in Delhi choosing a room in Bangalore: they should be able to rule a room in or out from their phone, and travel once, only to confirm.

**See a finished room: [open the demo](https://claude.ai/artifact/92uEsQJCF9asJ3nhjycD2V).** It is a real bedroom, built from one phone video. Give it a few seconds to load, then swipe to look around and tap a white ring to walk. Its size comes from a tape measure; what the app gets without one is under [How accurate it is](#how-accurate-it-is).

## Run it

You need Python 3.10 to 3.14 and about 5 GB of free disk. No graphics card is needed. On a Mac: an M-series chip and macOS 14 or newer.

Windows:

```powershell
py -3.12 -m venv .venv          # or whichever of 3.10 to 3.14 you have: py -0 lists them
.venv\Scripts\activate
pip install -r requirements.txt
```

Mac or Linux:

```bash
python3.13 -m venv .venv        # or 3.10 to 3.14. None yet? brew install python@3.13
source .venv/bin/activate
pip install -r requirements.txt
```

**Add your Claude API key.** Copy `.env.example` to `.env` (Finder hides both, so on a Mac use `cp .env.example .env` and `open -e .env`) and put the key after `ANTHROPIC_API_KEY=`:

```
ANTHROPIC_API_KEY=your-key-here
```

Start it and open http://localhost:8000:

```bash
python -m roomview serve
```

The first room also downloads two open models (1.9 GB, once). After that, a 90-second phone video took about 9 minutes, plus Claude's time and 1 to 4 minutes per repair round, on a 6-core laptop with no graphics card.

To open the page on a phone on the same Wi-Fi, start it with `--host 0.0.0.0` and visit `http://<your computer's IP>:8000`. Anyone on that network can then open it, so do this only on a network you trust.

Without the web page:

```bash
python -m roomview run room.mp4 --depth 12.5      # writes data/room/room.html
# add --whatsapp "+91 98765 43210" so questions go straight to the owner
```

### Good to know

- Without a key it still works, but nothing corrects the scale, so sizes are rougher. The page says so.
- The key's organisation must allow 30-day data retention, which Claude Opus 5.6 needs. If it does not, set `ROOMVIEW_CLAUDE_MODEL=claude-opus-5-5` in `.env`.
- What leaves your machine: up to 48 still frames, sent to the Claude API. The video itself does not, and the server deletes both once the room is built.
- The result is one HTML file of about 12 MB with everything inside. It opens offline and can be sent as a file. On an iPhone send the link instead: the file preview there does not run the page's code, so it shows a message and not the room.

## How to film

30 to 60 seconds, phone sideways or upright, normal 1x lens, lights on. Start at the door, walk in slowly and go around the room. Show every corner, the floor and the ceiling, and get the whole window, AC and fan in one view each: something cut in two by the picture edge has to be joined from two frames, and that seam shows. If you can, measure one wall with a tape and type it in: that fixes the scale of everything else.

No tape? Two other things work, and both are optional boxes on the upload page:

- **Floor tiles.** Type the size of one square tile with its gap. Film the floor while walking along one row, wall to wall, both ways across the room. The app counts the tiles, cut pieces included. If it cannot see both walls, or the count does not fit the size of the tiles in the photos, it says so and changes nothing.
- **A thing of known size**, like a book standing against a wall. Film it with that wall in view from floor to ceiling. Claude points at it, and the code works out the ceiling height. This one needs the API key.

Tested on four videos of one real room, without Claude: width and length came within 3% of the tape every time, and the height 4 to 7% too tall, because tiles cannot measure height. The tape sizes were known while this was built, so this is not a blind test; more under [How accurate it is](#how-accurate-it-is).

## What the renter gets

- **Look around**: swipe like a panorama, tap a white ring to walk there.
- **Whole room** and **Floor plan**: the layout at a glance, with every wall in feet.
- **Will it fit?**: drop in a bed, table, wardrobe or their own size. It turns red when it does not fit, and says "too close to be sure" when the gap is smaller than our own error.
- **Measure**: tap any two points.
- **Ask the owner**: tap a spot, pick or type a question, and WhatsApp opens with it written, including where the spot is ("the wall behind the wooden wardrobe"). Nothing is sent until the renter presses send. If the owner gave a number at upload it opens their chat, and anyone with the page can see that number. If not, the renter picks the chat.
- **Person**: a 5'6" figure, because "9 ft wide" means little to most people.
- **Details**: how accurate the sizes are, how we know, which parts were never filmed, and what to check on the visit.

Parts of the room the video never showed are drawn with stripes. They are not made up.

## How it works

```
video ─► sharpest frames ─► camera positions + depth ─► walls, floor, ceiling
                           (Depth Anything 3, corrected)     (geometry)
                                                                │
                                   textured mesh ◄─ Claude fixes scale and walls,
                                         │          names things, writes the notes
                                         ▼
      3D room in one HTML file ◄─ Claude compares it with the photos, orders repairs,
                                  and it is rebuilt (up to 4 rounds)
```

The split that matters: **geometry measures, Claude judges.** Claude never estimates a length. It looks for things whose real size is known (floor tiles, doors, a mattress), points at their ends, and a tool compares the known size with the 3D model. It can also overrule a wall, for example when a mirror created a fake room behind it.

When the room is built, Claude gets photos and the model side by side and orders repairs for what looks broken, such as a doubled fan or a wardrobe in pieces. Each repair is judged by itself, at the spot it changed, and stays only if the model matches the photos better there.

| File | What it does |
|---|---|
| `roomview/frames.py` | picks sharp frames spread over the walk |
| `roomview/reconstruct.py` | camera positions, depth and a first guess of metres |
| `roomview/refine.py` | corrects camera positions and zoom so all frames agree |
| `roomview/layout.py` | finds the six planes of the room |
| `roomview/tools.py` | the measuring tools, and how several rulers are combined |
| `roomview/agent.py` | the Claude agent that uses those tools |
| `roomview/settle.py` | slides photos a little so they meet on walls and ceiling |
| `roomview/mesh.py`, `glb.py` | the textured 3D room |
| `roomview/repair.py` | compares the finished room with the photos, and the repair rounds |
| `web/viewer.*` | what the renter sees |
| `roomview/server.py`, `web/index.html` | upload page |


## How accurate it is

- **A second real bedroom, measured blind:** the estimate was written down before anyone gave a tape number. Width 0.8% too big, length 1.5% and height 2.3% too small, where the app claimed "within about 7%". The current version, run again without a tape, makes the width 4% too big, the length 3.5% too small and the height right. So expect up to about 5%, not 1%.
- **The first real bedroom:** four videos, no tape typed in and no Claude. Width and length came within 3%, the height 4 to 7% too tall. The method was corrected after seeing that tape, so this one is not a blind test. The finished room linked above is a different case: it uses the tape sizes and some repairs picked by hand, so a plain run looks rougher and gives slightly different sizes.
- **Six laser-scanned test rooms:** proportions within 1% in five, within 2.3% in the other. The size itself, before Claude or a tape corrects it, is 2 to 15% too small.
- **One run of the Claude agent with a real API key:** the first bedroom again, with a 60.5 cm floor tile and a 25 cm book given. It cost about $0.90. Width came out 2.6% too big, length 0.2% and height 6% too big. A book is too small to measure a high wall with: Claude read the height between 324 and 338 cm, the tape says 313. All four repair rounds were undone, because the check then scored the whole room and also threw out a good repair of a doubled fan. The check has been corrected since, and the app now joins a doubled fan without Claude. That correction was tested by playing similar repairs back, not yet with a new Claude run.

All numbers, and what went wrong on the way: [eval/RESULTS.md](eval/RESULTS.md).

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

They use a made-up room of exactly known size and a local stand-in for the Claude API, so they need no key and no downloads.

## Licences

`roomview/vendor/depth_anything_3` is part of [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) (Apache 2.0). The two model weights used, DA3-BASE and DA3METRIC-LARGE, are also Apache 2.0. Its larger models are non-commercial, so they are not used. `web/three.min.js` is three.js (MIT).
