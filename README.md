# 10-K "What Changed" Detector

Foundations of AI, Project 2. A small-scale rebuild of *Lazy Prices* (Cohen, Malloy & Nguyen,
Journal of Finance): measure how much a company rewrites the Risk Factors section of its 10-K
each year, test whether big rewrites predict worse stock returns, and add an LLM layer that
explains **what** changed, not just how much.

## Run the demo only (e.g. on a laptop for the presentation)

```bash
pip install streamlit pandas plotly
streamlit run app.py
```

The app only reads `outputs/*.csv` and `data/prices.csv`, so no downloads or models are needed.

## Run the full pipeline

```bash
pip install -r requirements.txt
export SEC_USER_AGENT="Your Name your.email@school.edu"   # SEC requires name + email
python 01_download.py        # 10-K HTML from SEC EDGAR -> data/raw/         (~40 min first time)
python 02_extract.py         # Item 1A text -> data/item1a/                   (~15 min)
python 03_scores.py          # change scores -> outputs/scores.csv            (~30 min, CPU)
python 04_llm_summaries.py   # LLM explanations -> outputs/llm_*.csv          (~25 min, free local model)
python 05_returns.py         # forward returns + backtest -> outputs/returns.csv
python 06_label_all_filings.py   # LLM labels the type of change in EVERY filing (overnight)
python 07_label_returns.py       # does the TYPE of change predict returns?
streamlit run app.py             # then "Check the AI" tab: grade 30 labels yourself
streamlit run app.py         # the demo
```

Every step caches to disk, so re-running only does new work. Settings (tickers, years,
thresholds, LLM model) live in `config.py`.

## What each script does

| Script | Plain-English job | Output |
| --- | --- | --- |
| `01_download.py` | Finds each company's SEC ID, lists its 10-Ks, downloads each one once | `outputs/filings.csv`, `data/raw/` |
| `02_extract.py` | Turns HTML into paragraphs and cuts out Item 1A. Flags extractions that look too short/long | `outputs/extracted.csv`, `data/item1a/` |
| `03_scores.py` | Compares each year to the year before: TF-IDF cosine (baseline), sentence embeddings (meaning), and paragraph matching (which paragraphs are new / removed) | `outputs/scores.csv`, `outputs/changed_paragraphs.csv` |
| `04_llm_summaries.py` | Sends only the most-changed paragraphs of the most-changed filings to an LLM (free local Qwen model by default, or Claude): label (new risk / removed risk / more severe / rewording) + 2-sentence summary | `outputs/llm_summaries.csv`, `outputs/llm_filing_summaries.csv` |
| `05_returns.py` | Buys the day after filing (no lookahead), measures 3- and 6-month return minus SPY, compares low/mid/high change groups | `outputs/returns.csv`, `outputs/group_results.csv` |
| `06_label_all_filings.py` | Asks the LLM for just a label (new risk / more severe / rewording) on the 4 most-changed new paragraphs of every filing. Saves as it goes; re-run to resume. `python 06_label_all_filings.py 5` tries 5 filings to check speed | `outputs/llm_labels_all.csv` |
| `07_label_returns.py` | Counts each filing's "serious" changes (new + more severe) and tests whether filings that add serious risks do worse than filings that are just rewording, including a 2x2 of amount × type of change | `outputs/label_returns.csv`, `outputs/label_group_results.csv` |
| `app.py` | Streamlit demo: change score by year, LLM summary, side-by-side paragraphs, stock vs SPY afterward, backtest tab | — |

## How the change score works

1. Glue lines that were broken mid-sentence back together (some filings put every
   printed line in its own HTML block).
2. Split Item 1A into **sentences** and embed each with `all-MiniLM-L6-v2`.
   Sentences, not paragraphs, because paragraph breaks in EDGAR HTML depend on
   typesetting and jump around between years (ConocoPhillips went 54 → 19 → 34 → 10
   "paragraphs" with the same text).
3. Match every sentence this year to its most similar sentence last year, and vice versa.
   Exact matches (ignoring numbers/punctuation) count as 1.0.
4. `change_score = 1 - average best-match similarity` (weighted by length, averaged over
   both directions so added **and** deleted text count). 0 = identical.
5. Separately, paragraphs whose best match is below 0.85 are listed as "new or changed"
   (or "removed") for the demo app and the LLM.

`change_score_tfidf = 1 - TF-IDF cosine` is the word-based baseline, closer to the paper's
measure. The two agree at a 0.89 correlation.

## Results (100 large US companies, 897 10-Ks filed 2018–2026, 777 year-over-year comparisons)

Filings are sorted into quintiles by change score **within each filing year** (as in Lazy
Prices). Excess return = stock minus SPY, starting the trading day after the filing.

| Quintile | Filings | Avg change score | Avg 3-month excess | Avg 6-month excess | Beat SPY (6m) |
| --- | --- | --- | --- | --- | --- |
| Q1 (low change) | 152 | 0.018 | −0.8% | −1.7% | 44% |
| Q2 | 156 | 0.033 | −1.8% | −2.0% | 43% |
| Q3 | 153 | 0.045 | +1.3% | +3.1% | 55% |
| Q4 | 156 | 0.061 | +0.9% | −0.3% | 39% |
| Q5 (high change) | 160 | 0.100 | +0.2% | −0.9% | 39% |

**No Lazy Prices effect in this sample.** Low-minus-high is −0.8% over 6 months
(t = −0.34, p = 0.74), and the long/short portfolio averages −1.1% a year. The earlier
10-company result (high-change firms *outperforming*) disappears at 100 companies: it was
driven by a few fast growers (NVDA, TSLA).

Why it may not show up here (for the paper's discussion):
- **Large caps only.** These are the most-watched stocks in the market; a slow-to-notice
  effect has the least room here. Lazy Prices covers the whole market.
- **What drives big rewrites.** The top scores are mostly corporate events the market
  already knows about: Linde (Praxair merger), CVS (Aetna deal), RTX (UTC–Raytheon merger),
  Pfizer (Upjohn spin-off). Plus 2021 has the highest average change score of any year,
  which fits the SEC's November 2020 overhaul of risk-factor disclosure rules
  (Regulation S-K Item 105) that made many firms restructure the section.
- **Small sample, short period**, SPY-only benchmark (no factor adjustment).

**Case study: NVDA, filed 2022-03-18** (9th most-changed of 777). New paragraphs on
crypto-mining demand, ransomware and a new ERP system. Over the next
6 months the stock trailed SPY by 37.9%.

## LLM layer

By default `04_llm_summaries.py` uses **Qwen2.5-1.5B-Instruct**, a free open-source model
that runs on a CPU (about 2 minutes per filing here). It labeled the 80 most-changed
paragraphs of the 10 most-changed filings: 47 "new risk", 33 "removed risk". It never chose
"more severe" or "just rewording", partly because only the most-changed paragraphs are
sent, and partly a small-model weakness (it also labeled NVIDIA's expanded ransomware
paragraph "new" when "more severe" fits better). A bigger model should do better.

**Better summaries with a GPU (free):** install [Ollama](https://ollama.com), then

```bash
ollama pull qwen3:8b
```

and run `python 04_llm_summaries.py` (`config.py` is already set to `LLM_BACKEND = "ollama"`
with `qwen3:8b`). The 8B model (~5.2 GB) fits a 6 GB graphics card; `qwen2.5:7b` is a
lighter fallback. Filings summarized by a different model are
redone automatically. `LLM_BACKEND = "claude"` uses Anthropic's API instead (paid).

## Checking the AI (labels v1 vs. v2)

- **v1** (`outputs/llm_labels_v1.csv`): the model saw only last year's single closest
  paragraph. A spot check of 16 random labels found ~10 clearly right. The main error:
  calling a risk "new" when last year covered it in a different paragraph.
- **v2** (`outputs/llm_labels_all.csv`, `PROMPT_VERSION` in 06): adds a "risk got less severe" (good news) label, like Lazy Prices' positive-tone changes; the model sees last year's
  three most similar paragraphs, explicit rules, and four worked examples.
- The app's **Check the AI** tab shows 30 fixed random paragraphs (excluding the ones used
  as prompt examples). You label them blind; it then shows how often v1 and v2 agree with you.
- v1 type-of-change result: the positive correlation (p = 0.01) disappears once each year is
  compared only with itself (p = 0.33), so there's no robust effect.

## Known issues / notes for the paper

- 20 filings are excluded because Item 1A could not be extracted: Wells Fargo (risk
  factors are in the annual-report exhibit, not the 10-K), GE from 2021 on, Citi 2018, and
  3M and AT&T for 2018–19. Intel, Morgan Stanley, Honeywell and McDonald's use a plain
  "Risk Factors" heading and are handled by a fallback, whose section ends are less exact
  (e.g. Intel's runs into some business text, consistently each year).
- Extraction was spot-checked; two bugs were found and fixed (hard line breaks inside
  paragraphs in older XOM filings; a heading glued to its first paragraph).
- Some "paragraphs" are bullet fragments or split at page breaks, which adds noise.
- MiniLM reads ~256 tokens per paragraph; longer paragraphs are cut off when embedded.
- yfinance only has companies that still trade (survivorship bias); mega-caps only.
- Groups are formed over the whole sample, not within each year; with more firms, rank
  within each filing year to control for years when everyone rewrote (e.g. COVID).
- XOM's ticker now maps to a new SEC company (ExxonMobil Holdings, 2026), so
  `config.CIK_OVERRIDES` points it at the old CIK.
