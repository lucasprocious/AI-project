# 10-K "What Changed" Detector

Foundations of AI, Project 2. A small-scale rebuild of *Lazy Prices* (Cohen, Malloy & Nguyen,
*Journal of Finance*, 2020): measure how much a company rewrites the Risk Factors section
(Item 1A) of its 10-K each year, test whether big rewrites predict worse stock returns, and
add an AI (large language model) layer that explains **what** changed, not just how much.

**Live demo (proof of concept):** https://lucasprocious.github.io/AI-project/site/

Search any of the 240 companies (type "nv" and NVDA comes up), see its change score by year,
the exact sentences that were added or dropped, the AI's label, and how the stock did vs. the
S&P 500 afterward. Also: Latest filings, Rankings of all 1,704 filings, Backtest, Method, and
a Check the AI page.

## Main finding

Across 2018–2026, the 10-Ks that changed the most did **not** do worse than the ones that
changed the least, in large caps or small caps. Sorting changes by type with the AI
("serious" vs. "just rewording") gave the same answer. None of the gaps is statistically
significant.

| 6-month return minus S&P 500 (SPY) | Changed the most (top 20%) | Changed the least (bottom 20%) | p-value |
| --- | --- | --- | --- |
| Large caps (100 companies, 777 comparisons) | −0.9% | −1.7% | 0.74 |
| Small caps (140 companies, 927 comparisons) | −2.6% | −2.5% | 1.00 |

| 6-month return minus SPY | Mostly new / more severe risks | Mostly just rewording | p-value |
| --- | --- | --- | --- |
| Large caps | −0.2% | −0.4% | 1.00 |
| Small caps | +0.8% | −5.6% | 0.11 |

Likely reasons it doesn't match the paper (details in `docs/paper_notes.md`): the paper's
data is 1995–2014 and published predictors usually shrink after publication (McLean &
Pontiff, 2016); 240 companies is a small sample with noisy returns; large caps are heavily
analyzed; and the method differs (meaning-based embeddings, Item 1A only, 6-month window).

## View the website on your own computer

No Python packages needed:

```bash
cd site
python -m http.server 8000
```

Then open http://localhost:8000. (Opening `index.html` directly from the file system won't
work, because browsers block it from loading the data files.)

## Run the full pipeline

```bash
pip install -r requirements.txt
export SEC_USER_AGENT="Your Name your.email@school.edu"   # the SEC requires a name + email
python 01_download.py            # 10-K HTML from SEC EDGAR -> data/raw/             (~40 min first time)
python 02_extract.py             # Item 1A text -> data/item1a/                       (~15 min)
python 03_scores.py              # change scores -> outputs/scores.csv                (~30 min, CPU)
python 04_llm_summaries.py       # AI summaries of the most-changed filings
python 05_returns.py             # returns after each filing + backtest -> outputs/returns.csv
python 06_label_all_filings.py   # AI labels the type of change in every filing (overnight)
python 07_label_returns.py       # does the TYPE of change predict returns?
python 08_build_site.py          # export everything to the website in site/
```

Small-cap sample: `python 00_pick_small_caps.py` picks the companies, then run steps 01–07
with `UNIVERSE=small` set (results go to `outputs_small/`):

```bash
UNIVERSE=small python 01_download.py        # Mac/Linux
$env:UNIVERSE="small"; python 01_download.py   # Windows PowerShell
```

Every step caches to disk, so re-running only does new work. Settings (companies, years,
thresholds, AI model) live in `config.py`. The raw filings, extracted text and embeddings
are not in the repository (too big); the scripts re-create them.

**AI model:** steps 04 and 06 use **Qwen3 8B**, a free open-source model, run locally with
[Ollama](https://ollama.com) (`ollama pull qwen3:8b`; needs about a 6 GB graphics card).
Nothing is sent to an outside service. `LLM_BACKEND = "claude"` in `config.py` uses
Anthropic's API instead (paid).

## What each file does

| File | Plain-English job | Output |
| --- | --- | --- |
| `config.py` | Shared settings: company lists, years, thresholds, AI model | — |
| `00_pick_small_caps.py` | Picks 200 random U.S. companies worth $300M–$2B (no hand-picking) | `small_cap_tickers.txt` |
| `01_download.py` | Finds each company's SEC ID, lists its 10-Ks, downloads each one once | `outputs/filings.csv`, `data/raw/` |
| `02_extract.py` | Turns the HTML into paragraphs and cuts out Item 1A. Flags extractions that look too short or long | `outputs/extracted.csv`, `data/item1a/` |
| `03_scores.py` | Compares each year to the year before with sentence embeddings (meaning) and TF-IDF (word overlap, the baseline), and lists which paragraphs are new, changed or removed | `outputs/scores.csv`, `outputs/changed_paragraphs.csv` |
| `04_llm_summaries.py` | Sends the most-changed paragraphs of the most-changed filings to the AI: label + 2-sentence summary | `outputs/llm_summaries.csv`, `outputs/llm_filing_summaries.csv` |
| `05_returns.py` | Buys the trading day after the filing (no lookahead), measures 3- and 6-month return minus SPY, compares the change-score quintiles | `outputs/returns.csv`, `outputs/group_results.csv` |
| `06_label_all_filings.py` | AI labels the 4 most-changed new paragraphs of every filing: new risk / more severe / less severe / just rewording. Saves as it goes; re-run to resume | `outputs/llm_labels_all.csv` |
| `07_label_returns.py` | Tests whether filings that add serious risks (new or more severe) do worse than filings that are just rewording | `outputs/label_returns.csv`, `outputs/label_group_results.csv` |
| `08_build_site.py` | Exports the results to small JSON files for the website | `site/data/` |
| `site/index.html` | The website (one hand-written HTML file, no framework) | — |
| `docs/paper_notes.md` | Findings, explanations and limitations collected for the paper | — |
| `outputs/reference_grades.csv` | Reference labels for the 30 Check the AI paragraphs, used to measure the AI's accuracy | — |

## How the change score works

1. Glue lines that were broken mid-sentence back together (some filings put every
   printed line in its own HTML block).
2. Split Item 1A into **sentences** and embed each with `all-MiniLM-L6-v2`.
   Sentences, not paragraphs, because paragraph breaks in EDGAR HTML depend on
   typesetting and jump around between years (ConocoPhillips went 54 → 19 → 34 → 10
   "paragraphs" with the same text).
3. Match every sentence this year to its most similar sentence last year, and vice versa.
   Exact matches (ignoring numbers and punctuation) count as 1.0.
4. `change_score = 1 − average best-match similarity` (weighted by length, averaged over
   both directions so added **and** deleted text count). 0 = identical.
5. Separately, paragraphs whose best match is below 0.85 are listed as "new or changed"
   (or "removed") for the website and the AI.

Scale: a typical filing scores about 0.04–0.05; 0.13 is above about 97% of filings; a
complete rewrite is about 0.5 (risk-factor language is always somewhat similar, so it never
gets near 1). `change_score_tfidf` (word-based, closer to the paper's measure) agrees with
the embedding score at a 0.89 correlation.

## How accurate is the AI?

The 30 paragraphs on the website's Check the AI page (random, fixed seed) were labeled by a
stronger model (Claude) as a reference grader, with a written reason for each
(`outputs/reference_grades.csv`).

| Prompt | What the AI saw | Exact label right | Serious vs. rewording right |
| --- | --- | --- | --- |
| v1 | last year's single closest paragraph | 37% (11/30) | 57% |
| v2 | last year's 3 closest paragraphs + rules + worked examples | 47% (14/30) | 57% |

A coin flip would get 50% on serious vs. rewording. v1 over-calls "new risk"; v2 over-calls
"just rewording". Better prompting helped, but the 8B model often ignores its own rules, so
the limit is model size. The main finding above does not depend on the AI: the change
score is deterministic math. The type-of-change test is limited by label accuracy and should
be read as inconclusive.

## Known issues and limitations

- **Survivorship bias:** both samples are companies that trade today; firms that went
  bankrupt or were bought out since 2018 are missing.
- 20 large-cap filings are excluded because Item 1A could not be extracted: Wells Fargo
  (risk factors are in an exhibit, not the 10-K), GE from 2021 on, Citi 2018, and 3M and
  AT&T for 2018–19. 39 small-cap filings are skipped because extraction was flagged.
  Intel, Morgan Stanley, Honeywell and McDonald's use a plain "Risk Factors" heading and are
  handled by a fallback whose section ends are less exact.
- The highest small-cap change scores are mostly reverse mergers and similar company
  makeovers, not ordinary disclosure changes.
- 2021 has the highest average change score of any year, which fits the SEC's November
  2020 overhaul of risk-factor rules (Regulation S-K Item 105).
- The 0.85 paragraph-matching cutoff can't tell "deleted" from "heavily reworded"; the
  website labels removed paragraphs that still have a close match (≥ 0.6) as rewritten.
- MiniLM reads about 256 tokens per sentence or paragraph; longer text is cut off when embedded.
- Benchmark is SPY only (no factor adjustment); returns come from Yahoo Finance (`yfinance`).
- XOM's ticker now maps to a new SEC company (ExxonMobil Holdings, 2026), so
  `config.CIK_OVERRIDES` points it at the old CIK.
- Website data runs through 2026-11-30 and is not updated automatically.
