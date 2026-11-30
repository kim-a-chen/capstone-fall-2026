# The project website

This branch holds the website of our capstone project, *A layer after the speech recogniser, for dysarthric
speech* (Kim Chen, Niha Malhotra, Kevin Pradjinata; Berkeley MIDS DATASCI 210, Fall 2026), and nothing else.
GitHub Pages serves the `docs/` folder of this branch at https://kim-a-chen.github.io/capstone-fall-2026/.

The project is on the `kchen` branch. The application that takes audio is on the `demo` branch.

## What is here

```
site/                    the landing page: index.html and site.css, plain HTML and CSS; team/ holds the team photos
app/                     the demo embedded in the page: the application's "Test set replay" view, reading a file
app/public/replay.json   what the application shows for the sentences on the site
tools/export_replay.py   writes replay.json with the application's own code
tools/build.sh           builds app/ and assembles docs/
docs/                    the published site, as built: do not edit by hand
```

## What the site may contain

- **Sentences from SAP-Hypo5 only, and only the ones in `replay.json`**: the four example sentences from our
  presentation and a fixed sample of 201 test sentences. SAP-Hypo5 is public under the MIT licence and is credited
  on the page.
- **Nothing from TORGO**: no recording and no transcript. Its terms allow academic, non-profit use and do not
  grant redistribution.
- No model runs on the site. The demo shows answers our system gave beforehand.

## Changing the landing page

Edit `site/index.html` or `site/site.css`, then run `sh tools/build.sh` and commit `site/` and `docs/` together.
The numbers in "What we measured" come from the project's results files on the `kchen` branch
(`results/corrector/judge_editor_3b_published.json`, `results/transfer/torgo.json`); check them there before
changing them.

**The recording of the live app.** The "Live app" section has a placeholder. To add the recording, save the file
as `docs/media/live-demo.mp4`, and in `site/index.html` replace the `<div class="video-slot">…</div>` block with:

```html
<video class="video-slot" controls preload="metadata" src="media/live-demo.mp4"></video>
```

Then run `sh tools/build.sh`; it leaves `docs/media/` alone. Keep the file under 100 MB (GitHub's limit for one
file), and do not include TORGO recordings in it.

## Rebuilding the demo's sentences

`replay.json` is written from the application's prepared data, so it needs the `demo` branch checked out and set
up with every test sentence prepared (`scripts/setup_demo.py --replay` there):

```bash
cd <the demo branch's folder>
uv run python <this folder>/tools/export_replay.py      # --sample 200 --seed 0 by default
cd <this folder> && sh tools/build.sh
```

The demo's components (`app/src/components/`, `app/src/types.ts`) are copies of the application's
(`webapp/frontend/src/` on `demo`). If the application's replay view changes, copy those files again; `app/src/api.ts`
and `app/src/App.tsx` are this branch's own and stay.

## Looking at it before publishing

`docs/` is a plain folder of files. Serve it with any static file server and open it in a browser, for example:

```bash
cd docs && python3 -m http.server 8080      # then open http://localhost:8080
```

The demo loads `replay.json`, which a browser only allows from a server, so opening `docs/index.html` directly
from disk shows the page without the demo's sentences.
