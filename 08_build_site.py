"""
08_build_site.py - export the results to a static website (site/), Bloomberg-terminal style.

What it does, in plain terms:
  1. Reads the CSV outputs for both samples (outputs/ = large caps, outputs_small/ = small caps).
  2. Writes small JSON files the website reads:
       site/data/index.json      every company (for the search box), headline numbers,
                                 top changers, and the backtest tables
       site/data/t/<A-Z>.json    per company: every filing's change score, returns,
                                 AI labels and summaries, the most-changed paragraphs
                                 (new words marked), and the stock vs. SPY price path
  3. The page itself is site/index.html (hand-written, not generated).

The website needs no Python to view. Open it with a tiny local web server:
    cd site
    python -m http.server 8000        then open http://localhost:8000
(or publish the site folder anywhere that serves static files).

Run:  python 08_build_site.py
"""
import difflib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import config

SITE = config.ROOT / "site"
SAMPLES = {"L": config.ROOT / "outputs", "S": config.ROOT / "outputs_small"}
PRICE_FILES = {"L": config.DATA / "prices.csv", "S": config.DATA / "prices_small.csv"}
NEW_PARAS, REMOVED_PARAS, MAX_WORDS = 4, 2, 130


def read(folder, name):
    path = folder / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def num(x, digits=4):
    return None if x is None or pd.isna(x) else round(float(x), digits)


def company_names():
    """Company names for the search box: from the SEC list if downloaded, else a cached CSV."""
    cache = config.OUT / "company_names.csv"
    sec = config.DATA / "company_tickers.json"
    if sec.exists():
        rows = json.loads(sec.read_text()).values()
        names = pd.DataFrame([(r["ticker"], r["title"]) for r in rows], columns=["ticker", "name"])
        names = names.drop_duplicates("ticker")
        names.to_csv(cache, index=False)
    names = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["ticker", "name"])
    out = {}
    for t, n in zip(names.ticker, names.name):
        n = re.sub(r"\s*/[A-Z]{2}/?$", "", str(n)).strip()     # "PVH CORP. /DE/" -> "PVH CORP."
        out[t] = n.title() if n.isupper() else n                  # SEC names are often all caps
    return out


def cut(text):
    words = str(text).split()
    return " ".join(words[:MAX_WORDS]) + (" …" if len(words) > MAX_WORDS else "")


def marked(new, old):
    """New text as [[chunk, 1 if the words are not in old], ...] so the page can highlight them."""
    a, b = str(old).split(), str(new).split()
    out = []
    for tag, _, _, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if j2 > j1:
            out.append([" ".join(b[j1:j2]), int(tag in ("replace", "insert"))])
    return out


def build_sample(code, names):
    out = SAMPLES[code]
    scores, returns = read(out, "scores.csv"), read(out, "returns.csv")
    if scores.empty:
        return None, {}
    changed = read(out, "changed_paragraphs.csv")
    labels = read(out, "llm_labels_all.csv")
    summaries, filing_sums = read(out, "llm_summaries.csv"), read(out, "llm_filing_summaries.csv")
    prices = pd.read_csv(PRICE_FILES[code], index_col=0, parse_dates=True)

    df = scores.merge(returns[["ticker", "filing_date", "excess_3m", "excess_6m", "ret_6m", "group"]],
                      how="left", on=["ticker", "filing_date"])
    lab = {} if labels.empty else {
        (t, d, x): c for t, d, x, c in zip(labels.ticker, labels.filing_date, labels.this_year, labels.category)
        if isinstance(c, str) and c}
    sm = {} if summaries.empty else {
        (t, d, x): (c, s) for t, d, x, c, s in zip(summaries.ticker, summaries.filing_date,
                                                    summaries.this_year, summaries.category, summaries.summary)}
    fsum = {} if filing_sums.empty else dict(zip(zip(filing_sums.ticker, filing_sums.filing_date),
                                                 filing_sums.overall_summary))
    changed = changed[changed.words >= 25].sort_values("similarity")
    top_new = changed[changed.kind == "new_or_changed"].groupby(["ticker", "filing_date"]).head(NEW_PARAS)
    top_rem = changed[changed.kind == "removed"].groupby(["ticker", "filing_date"]).head(REMOVED_PARAS)
    paras = pd.concat([top_new, top_rem]).groupby(["ticker", "filing_date"])

    companies = {}
    for t, g in df.sort_values("filing_date").groupby("ticker"):
        filings = []
        for f in g.itertuples():
            key = (t, f.filing_date)
            ps = []
            if key in paras.groups:
                for p in paras.get_group(key).itertuples():
                    cat, summ = None, None
                    if (t, f.filing_date, p.this_year) in sm:
                        cat, summ = sm[(t, f.filing_date, p.this_year)]
                    elif p.kind == "new_or_changed":
                        cat = lab.get((t, f.filing_date, p.this_year))
                    new, old = cut(p.this_year), cut(p.last_year_closest)
                    ps.append({"k": "n" if p.kind == "new_or_changed" else "r", "sim": num(p.similarity, 3),
                               "cat": cat if isinstance(cat, str) else None,
                               "sum": summ if isinstance(summ, str) else None,
                               # for a removed paragraph the highlighted text is last year's
                               "hi": marked(new, old) if p.kind == "new_or_changed" else marked(old, new),
                               "other": old if p.kind == "new_or_changed" else new})
            counts = {}
            for p in ps:
                if p["k"] == "n" and p["cat"]:
                    counts[p["cat"]] = counts.get(p["cat"], 0) + 1
            px = None
            if t in prices.columns and config.BENCHMARK in prices.columns:
                after = prices.loc[prices.index > pd.Timestamp(f.filing_date), [t, config.BENCHMARK]].iloc[:127].dropna()
                if len(after) > 1:
                    g2 = (after / after.iloc[0] - 1) * 100
                    px = {"s": [round(v, 1) for v in g2[t]], "b": [round(v, 1) for v in g2[config.BENCHMARK]]}
            filings.append({"d": f.filing_date, "prev": f.prev_filing_date, "score": num(f.change_score),
                            "tfidf": num(f.change_score_tfidf), "nc": int(f.n_changed), "nr": int(f.n_removed),
                            "pct": num(f.pct_text_changed, 1), "len": num(f.length_change_pct, 1),
                            "words": int(f.words), "ex3": num(f.excess_3m), "ex6": num(f.excess_6m),
                            "r6": num(f.ret_6m), "q": f.group if isinstance(f.group, str) else None,
                            "summary": fsum.get(key), "counts": counts, "paras": ps, "px": px})
        companies[t] = {"name": names.get(t, t), "u": code, "filings": filings}

    groups = read(out, "group_results.csv")
    type_res = read(out, "label_group_results.csv")
    summary = {
        "companies": int(df.ticker.nunique()), "filings": int(len(read(out, "filings.csv"))),
        "comparisons": int(len(df)), "median_score": num(df.change_score.median()),
        "avg_score": num(df.change_score.mean()),
        "quintiles": [{"g": r.group, "n": int(r.filings), "score": num(r.avg_change_score),
                       "ex6": num(r.avg_excess_6m), "hit": num(r.hit_rate_6m, 3)} for r in groups.itertuples()],
        "types": [] if type_res.empty else [
            {"grouping": r.grouping, "g": str(r.group), "n": int(r.filings), "ex6": num(r.avg_excess_6m),
             "hit": num(r.beat_spy_6m, 3)} for r in type_res.itertuples()],
        "top": [{"t": r.ticker, "d": r.filing_date, "score": num(r.change_score), "pct": num(r.pct_text_changed, 1),
                 "ex6": num(r.excess_6m)} for r in df.nlargest(12, "change_score").itertuples()],
    }
    return summary, companies


def main():
    names = company_names()
    (SITE / "data" / "t").mkdir(parents=True, exist_ok=True)
    index = {"samples": {}, "companies": []}
    by_letter = {}
    for code in SAMPLES:
        summary, companies = build_sample(code, names)
        if summary is None:
            continue
        index["samples"][code] = summary
        for t, c in companies.items():
            index["companies"].append({"t": t, "n": c["name"], "u": code, "k": len(c["filings"]),
                                       "max": max((f["score"] or 0) for f in c["filings"])})
            by_letter.setdefault(t[0].upper(), {})[t] = c
    index["companies"].sort(key=lambda c: c["t"])
    (SITE / "data" / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    for old in (SITE / "data" / "t").glob("*.json"):
        old.unlink()
    total = 0
    for letter, comps in by_letter.items():
        path = SITE / "data" / "t" / f"{letter}.json"
        path.write_text(json.dumps(comps, separators=(",", ":")))
        total += path.stat().st_size
    print(f"Wrote {len(index['companies'])} companies in {len(by_letter)} files "
          f"({total / 1e6:.1f} MB) + data/index.json -> site/")


if __name__ == "__main__":
    main()
