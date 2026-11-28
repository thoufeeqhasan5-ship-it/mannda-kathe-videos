# Mannda Kathe (ಮಣ್ಣ್‌ದ ಕತೆ) — Tulu video maker

Turns a Tulu script in `topics/` into a 9:16 short with voice, Wikimedia Commons photos, captions and music.
Runs free on GitHub Actions.

## Make a video
Actions → **Make Mannda Kathe video** → Run workflow → topic `01`, voice `Suresh`, style → Run.

Styles:
- `animated` — free AI paintings (Pollinations.ai, falling back to Hugging Face FLUX with `HF_TOKEN`) made from each shot's `prompt`, animated with a depth (2.5D) camera move and effects (`fx`: night, fire, embers, smoke, water, sun, lamp, motes, shake). Shots without a `prompt`, or whose painting fails, use a Commons photo from `q`. See `scripts/animate.py`.
- `photo` — Wikimedia Commons photos with a slow zoom.

## Add a new video
Add `topics/02.json`, `topics/03.json` … in the same format as `topics/01.json`.

## Use a real Tulu voice
Upload a recording as `voice/01.m4a` (same number as the topic). It is used instead of the AI voice.

## Needs
The secret `HF_TOKEN` (a free Hugging Face Read token) in Settings → Secrets and variables → Actions.
