# web-robot-detection

Spotting robots in server logs from how a session behaves, not from what
it claims to be. Trained on 67,352 labelled sessions from a university
library's search engine (one month, 4.1 million requests), using 30
behavioural features per session: timing, response codes, page depth,
file types, referrers, bytes transferred.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="Browsing behavior gives most robots away. “no referrer” rule 12.9%; logistic regression 73.4%; gradient boosting 91.4%">
</picture>

## Results

From `metrics.json`, written by `python train.py`. Robots are the positive
class (20% of sessions). The test set is a stratified 25% hold-out
(16,838 sessions).

| Model | ROC-AUC | PR-AUC | Recall at 1% FPR | Recall at 0.1% FPR |
|---|---:|---:|---:|---:|
| Always "human" | 0.500 | 0.200 | – | – |
| Rule: share of requests with no referrer | 0.943 | 0.749 | 12.9% | 1.3% |
| Logistic regression (log-scaled) | 0.984 | 0.944 | 73.4% | 28.3% |
| **Gradient boosting** | **0.996** | **0.986** | **91.4%** | **69.5%** |

"Recall at 1% FPR" is the share of robots flagged when 1 in 100 human
sessions is flagged by mistake. For a site with mostly human traffic,
that is the number that decides whether a detector is usable.

**Short sessions are harder.** A detector often has to decide after a few
requests:

| Sessions | Count | Robot share | ROC-AUC | Recall at 1% FPR |
|---|---:|---:|---:|---:|
| 1–3 requests | 5,340 | 50.5% | 0.985 | 75.8% |
| More than 3 | 11,498 | 5.9% | 0.999 | 98.1% |

**What the model leans on** (drop in PR-AUC when the feature is shuffled):
the share of requests with no referrer dominates (0.36), followed by
bytes transferred (0.038), the HTML-to-JavaScript ratio (0.021) and page
popularity (0.020). Robots rarely arrive from a link.

## How the labels were made

This matters more than the model. In the original paper a session counts
as a robot if its user-agent string parses as a bot, matches the COUNTER
or Matomo robot lists, requests `/robots.txt`, or was marked by hand.
Everything else is "human".

So the model learns to recognise **bots that identify themselves**. A
bot that sends a browser user-agent and never reads `robots.txt` is
labelled human here. The evaluation cannot measure how well it catches
those, though they are the ones that matter most. The user-agent itself
is not a feature, so the model cannot just read the label back.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download.py   # the 16 MB labelled feature file into data/
python train.py              # prints and writes metrics.json
```

## Limitations

- **Self-declared bots only.** See above. Treat 0.996 as how well behaviour
  predicts the labelling procedure, not as a catch rate for real-world
  evasive bots.
- **Random split.** Sessions are split at random, and one crawler produces
  many sessions, so test sessions may come from crawlers seen in training.
  The data has no IP or user-agent column to group by, so a stricter
  split is not possible. Expect lower numbers on new crawlers.
- **One site, one month.** A library search engine in March 2018.
  Referrer and file-type habits differ on other sites.
- **Missing values.** 14,407 one-request sessions have no timing spread or
  switching factor. The boosted model handles that natively; the linear
  model gets zeros plus a missing-value flag.

## Data

[Web robot detection - Server logs](https://zenodo.org/records/3477932),
Lagopoulos & Tsoumakas, Aristotle University of Thessaloniki, CC BY 4.0.
Paper: "Content-aware web robot detection", *Applied Intelligence* 50
(2020), doi:10.1007/s10489-020-01754-9. Downloaded by
`scripts/download.py`, not included here.

## License

MIT, for the code in this repository.
