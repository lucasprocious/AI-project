# 10-K "What Changed" Detector

Foundations of AI, Project 2. A small-scale rebuild of *Lazy Prices* (Cohen, Malloy & Nguyen,
Journal of Finance): measure how much a company rewrites the Risk Factors section of its 10-K
each year, test whether big rewrites predict worse stock returns, and add an LLM layer that
explains **what** changed, not just how much.

## Run it

```bash
pip install -r requirements.txt
export SEC_USER_AGENT="Your Name your.email@school.edu"   # SEC requires name + email
python 01_download.py        # 10-K HTML from SEC EDGAR -> data/raw/         (~5 min first time)
python 02_extract.py         # Item 1A text -> data/item1a/                   (~1 min)
python 03_scores.py          # change scores -> outputs/scores.csv            (~2 min, CPU)
export ANTHROPIC_API_KEY=sk-ant-...                        # optional
python 04_llm_summaries.py   # LLM explanations -> outputs/llm_*.csv          (skips without a key)
python 05_returns.py         # forward returns + backtest -> outputs/returns.csv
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
| `04_llm_summaries.py` | Sends only the most-changed paragraphs of the most-changed filings to Claude: label (new risk / removed risk / more severe / rewording) + 2-sentence summary | `outputs/llm_summaries.csv`, `outputs/llm_filing_summaries.csv` |
| `05_returns.py` | Buys the day after filing (no lookahead), measures 3- and 6-month return minus SPY, compares low/mid/high change groups | `outputs/returns.csv`, `outputs/group_results.csv` |
| `app.py` | Streamlit demo: change score by year, LLM summary, side-by-side paragraphs, stock vs SPY afterward, backtest tab | — |

## How the change score works

1. Split Item 1A into paragraphs (12+ words; shorter lines are headings/page numbers).
2. Embed each paragraph with `all-MiniLM-L6-v2` (384 numbers capturing meaning).
3. Match every paragraph this year to its most similar paragraph last year, and vice versa.
   Exact matches (ignoring numbers/punctuation) count as 1.0.
4. `change_score = 1 - average best-match similarity` (weighted by paragraph length,
   averaged over both directions so added **and** deleted text count). 0 = identical.
5. Paragraphs whose best match is below 0.85 are "new or changed" (or "removed").

`change_score_tfidf = 1 - TF-IDF cosine` is the baseline, closer to the paper's word-based
measure. The two agree at a 0.82 correlation on the first sample.

## First results (10 tickers, 90 10-Ks filed 2018–2026, 80 year-over-year comparisons)

| Change group | Filings | Avg change score | Avg 6-month excess return |
| --- | --- | --- | --- |
| Low | 27 | 0.029 | −1.8% |
| Mid | 26 | 0.054 | +3.1% |
| High | 27 | 0.091 | +11.2% |

On this sample the direction is the **opposite** of Lazy Prices (low-minus-high = −13% over
6 months, t = −1.66, p = 0.11, not significant). Likely reason: 10 mega-caps over a period when
the fastest growers (NVDA, TSLA) were also rewriting their risk factors the most. This is a
pipeline test; scale to 50–100 names before drawing conclusions.

Case-study candidate: **NVDA, filed 2022-03-18**, the most-changed filing in the sample
(0.198, 74 new/changed paragraphs: crypto-mining demand, ransomware, a new ERP system).
Over the next 6 months the stock trailed SPY by 37.9%.

## Known issues / notes for the paper

- Extraction was spot-checked; two bugs were found and fixed (hard line breaks inside
  paragraphs in older XOM filings; a heading glued to its first paragraph).
- Some "paragraphs" are bullet fragments or split at page breaks, which adds noise.
- MiniLM reads ~256 tokens per paragraph; longer paragraphs are cut off when embedded.
- yfinance only has companies that still trade (survivorship bias); mega-caps only.
- Groups are formed over the whole sample, not within each year; with more firms, rank
  within each filing year to control for years when everyone rewrote (e.g. COVID).
- XOM's ticker now maps to a new SEC company (ExxonMobil Holdings, 2026), so
  `config.CIK_OVERRIDES` points it at the old CIK.
