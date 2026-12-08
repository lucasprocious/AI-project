"""
06_label_all_filings.py - label the TYPE of change in every filing (slow; run overnight).

Why: 05_returns.py tested whether the AMOUNT of change predicts returns (it didn't).
This step lets us test whether the KIND of change does: do filings that add new or
more severe risks do worse than filings that are just rewording?

What it does, in plain terms:
  1. For every scored filing, takes its LABEL_ALL_PARAGRAPHS (default 4) most-changed
     paragraphs that are new or rewritten this year (at least 25 words).
     Removed paragraphs are left out: the question is what the company ADDED.
  2. Asks the LLM for a label only (new risk / risk got more severe / just rewording),
     no summary, so each paragraph takes seconds instead of a minute.
  3. Saves every answer to outputs/llm_labels_all.csv right away. If you stop it
     (Ctrl+C) or the PC restarts, run it again and it continues where it left off.

Uses the same model as 04 (LLM_BACKEND in config.py; "ollama" = Qwen3 8B on your GPU).
The 04 summaries (for the demo app) are separate and are not touched.

Run:  python 06_label_all_filings.py            (everything, a few hours)
      python 06_label_all_filings.py 5          (just 5 filings, to check speed first)
"""
import importlib
import sys
import time

import pandas as pd

import config

llm_module = importlib.import_module("04_llm_summaries")   # reuse the 04 model code

MIN_WORDS = 25


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    scores = pd.read_csv(config.OUT / "scores.csv")
    changed = pd.read_csv(config.OUT / "changed_paragraphs.csv")
    candidates = (changed[(changed.kind == "new_or_changed") & (changed.words >= MIN_WORDS)]
                  .sort_values("similarity")
                  .groupby(["ticker", "filing_date"])
                  .head(config.LABEL_ALL_PARAGRAPHS))

    backends = {"local": (llm_module.LocalLLM, config.LOCAL_MODEL),
                "ollama": (llm_module.OllamaLLM, config.OLLAMA_MODEL)}
    if config.LLM_BACKEND not in backends:
        sys.exit("06 runs on a free local model: set LLM_BACKEND to 'ollama' or 'local'.")
    backend_class, model_name = backends[config.LLM_BACKEND]

    out_path = config.OUT / "llm_labels_all.csv"
    done = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame()
    if not done.empty:
        done = done[done.model == model_name]   # labels from another model get redone
    already = set(zip(done.ticker, done.filing_date)) if not done.empty else set()

    filings = [f for f in scores.itertuples() if (f.ticker, f.filing_date) not in already]
    if limit:
        filings = filings[:limit]
    if not filings:
        print(f"Every filing is already labeled by {model_name}.")
        return
    llm = backend_class()
    print(f"{len(already)} filings done before, {len(filings)} to go.\n")

    start = time.time()
    for i, f in enumerate(filings, start=1):
        paras = candidates[(candidates.ticker == f.ticker) & (candidates.filing_date == f.filing_date)]
        rows = []
        for p in paras.itertuples():
            prompt = (f"{f.ticker} 10-K filed {f.filing_date}. Compare this risk factor paragraph "
                      f"with the closest one from last year.\n\n{llm_module.paragraph_text(p)}\n\n"
                      f"Choose one category:\n{llm_module.CATEGORY_HELP}\n"
                      "If last year's paragraph already covers the same risk, it is NOT a "
                      "new risk: decide between 'risk got more severe' and 'just rewording'.\n\n"
                      'Answer only with JSON: {"category": "..."}')
            try:
                label = llm_module.parse_label(llm.ask(prompt, max_new_tokens=25), p.kind)
            except Exception as e:   # one bad paragraph shouldn't stop an overnight run
                print(f"   {f.ticker} {f.filing_date}: failed ({e}), skipping paragraph")
                continue
            rows.append({"ticker": f.ticker, "filing_date": f.filing_date,
                         "similarity": p.similarity, "words": p.words,
                         "category": label["category"], "this_year": p.this_year,
                         "last_year_closest": p.last_year_closest, "model": model_name})
        if paras.empty:   # nothing changed enough to label: record that, so it isn't retried
            rows.append({"ticker": f.ticker, "filing_date": f.filing_date, "category": "",
                         "model": model_name})
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(out_path, index=False)

        per_filing = (time.time() - start) / i
        left_min = per_filing * (len(filings) - i) / 60
        cats = ", ".join(r["category"] or "-" for r in rows)
        print(f"[{i}/{len(filings)}] {f.ticker} {f.filing_date}: {cats}   "
              f"(~{left_min / 60:.1f} h left)", flush=True)

    print("\nDone -> outputs/llm_labels_all.csv. Next: python 07_label_returns.py")


if __name__ == "__main__":
    main()
