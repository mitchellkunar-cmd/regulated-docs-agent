# Running the demo app

A thin local web app over the project's own Python code (`src/rdagent/app/`). It uses only the standard library's HTTP server, has no build step, and needs no credentials in its default mode.

## Start it

```bash
pip install -e ".[dev]"
python -m rdagent.app                 # http://127.0.0.1:8765
python -m rdagent.app --port 9000     # another port
```

Stop it with Ctrl+C.

## What it shows

| Tab | What it does | Where the data comes from |
|---|---|---|
| Research | Pick a collection and one of the 73 development questions; see the answer or the decline, each claim with its quote, and each passage's document, version, jurisdiction and section; follow the execution trace step by step | recorded runs in `results/frozen/2026-12-15-phase4/`, labeled "recorded" |
| | Type a new question | the deterministic evidence answerer (`structured+evidence`, no model), labeled as neither A nor E |
| Compare | A and E side by side on one question: outcome, claims, cost, latency, passages, model calls, verification and completeness decisions | paired replays (identical generations) or the separate live runs; the label says which |
| Evaluation | Development comparison, historical test benchmark and independent validation, in separate sections with exact counts; human-label progress | `results/bench/`, the frozen manifests, `evals/human_labels/` |
| Human review | Blind labeling of answers and claims; automated verdicts hidden; CSV export and import | `evals/scorer_calibration/sheet.csv`, `results/bench/verification_audit.csv`, `results/bench/accepted_claims_audit.csv`; labels appended to `evals/human_labels/<dataset>.jsonl` |
| About | What the app is, what it isn't, and its data sources | |

The trace shows retrieval, evidence selection, generation, each verification step, repair, the completeness check, any follow-up search and the final answer or decline. It never shows the model's raw output, reasoning, prompts or credentials.

## Deep links

| Link | Opens |
|---|---|
| `#research/<question id>/<A or E>/<live or replay>/<run 0-2>` | a recorded answer, for example `#research/ins-002/A/live/0` |
| `#compare/<question id>/<replay or live>/<run 0-2>` | a comparison, for example `#compare/adv-fda-06/replay/0` |
| `#review/<dataset>` | a labeling queue: `scorer_calibration`, `verification_audit` or `accepted_claims_audit` |
| `#evaluation`, `#about` | those tabs |

## Human review

- Pick a dataset and enter a reviewer name. Items come in a fixed shuffled order, identified by a hash of their content, not by their position in the source sheet.
- Each item asks only its dataset's questions, answered yes, no, partial, uncertain or not applicable, plus notes. Automated verdicts and earlier labels are not shown.
- Each label is appended to `evals/human_labels/<dataset>.jsonl` with the reviewer and a timestamp. The latest label per item and reviewer counts.
- Export writes a CSV of your labels. Import accepts that CSV back, and refuses any file that carries automated-verdict columns.
- Agreement between reviewers is measured with `python scripts/human_label_agreement.py`; comparison with automated verdicts only with `--automated`, after agreement.

No labels are shipped. Labels must come from people; the app never fills them in.

## Live mode (costs money; off by default)

```bash
python -m rdagent.app --live --live-cap 0.25
```

- Lets configurations A and E answer new questions by calling Claude Haiku 5.5. Needs credentials (`ant auth login`, `ANTHROPIC_API_KEY` or `ANTHROPIC_API_KEY_FILE`).
- Spending is capped (default $0.25, maximum $2) and recorded in `.cache/spend/app-live.json`, which persists across restarts. The app refuses a question once the next call could cross the cap.
- The page labels A and E "live, costs money" in this mode. Live requests are limited to 4 a minute.
- Live mode is refused when the app is bound to anything other than a loopback address. Off loopback, the app is also read-only (no labeling).

There is no public demo. Do not expose the app to a network: it has no authentication.

## Screenshots

The images in `docs/screenshots/` were taken from the running app with headless Microsoft Edge (Chrome works the same way). Start the app, then for each page:

```bash
msedge --headless=new --disable-gpu --hide-scrollbars --window-size=1440,1000 \
  --user-data-dir="$(mktemp -d)" --virtual-time-budget=4000 \
  --screenshot=docs/screenshots/research.png "http://127.0.0.1:8765/#research/ins-002/A/live/0"
```

Use a fresh `--user-data-dir` for each shot; with a shared profile, later launches are handed to the first instance and write no file. The pages used: `#research/ins-002/A/live/0`, `#compare/adv-fda-06/replay/0`, `#evaluation`, `#review/scorer_calibration` and `#about`.
