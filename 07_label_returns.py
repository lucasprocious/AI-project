"""
07_label_returns.py - does the TYPE of change predict returns? (needs 05 and 06 first)

05_returns.py asked: do filings that changed A LOT do worse? (Answer: no.)
This asks the sharper question: do filings that ADD NEW OR MORE SEVERE RISKS do worse
than filings whose changes are just rewording?

What it does, in plain terms:
  1. For each filing, counts how many of its labeled paragraphs (from 06) the LLM called
     "new risk" or "risk got more severe" = the filing's "serious changes".
     serious_share = serious changes / paragraphs labeled (0 to 1).
  2. Joins that to the filing's 3- and 6-month return vs SPY (from 05, no lookahead).
  3. Compares returns:
       a) by number of serious changes (0, 1-2, 3+)
       b) "mostly serious" (share >= 50%) vs "mostly rewording" + a t-test,
          also with each year's average removed (so one good or bad year can't drive it)
       c) Spearman correlation: more serious changes -> lower returns?
       d) a 2x2: big vs small change score  x  serious vs rewording,
          to see if the type of change matters once you know the amount

Outputs:
  outputs/label_returns.csv        one row per filing: label counts + returns
  outputs/label_group_results.csv  average returns by group (for the paper/slides)

Run:  python 07_label_returns.py
      python 07_label_returns.py v1     (same test on the first version's labels)
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats

import config

SERIOUS = ["new risk", "risk got more severe"]          # bad news
GOOD = ["risk got less severe", "removed risk"]          # good news


def summarize(df, group_col):
    g = df.groupby(group_col, observed=True)
    return pd.DataFrame({
        "filings": g.size(),
        "avg_excess_3m": g.excess_3m.mean(),
        "avg_excess_6m": g.excess_6m.mean(),
        "beat_spy_6m": g.excess_6m.apply(lambda x: (x.dropna() > 0).mean()),
    })


def welch(a, b):
    a, b = a.dropna(), b.dropna()
    return stats.ttest_ind(a, b, equal_var=False).pvalue


def main():
    v1 = len(sys.argv) > 1 and sys.argv[1] == "v1"
    labels_path = config.OUT / ("llm_labels_v1.csv" if v1 else "llm_labels_all.csv")
    suffix = "_v1" if v1 else ""
    if not labels_path.exists():
        sys.exit("No outputs/llm_labels_all.csv yet: run python 06_label_all_filings.py first.")
    labels = pd.read_csv(labels_path)
    returns = pd.read_csv(config.OUT / "returns.csv")

    labeled = labels[labels.category.notna() & (labels.category != "")]
    counts = labeled.groupby(["ticker", "filing_date"]).agg(
        n_labeled=("category", "size"),
        n_new=("category", lambda c: (c == "new risk").sum()),
        n_more_severe=("category", lambda c: (c == "risk got more severe").sum()),
        n_rewording=("category", lambda c: (c == "just rewording").sum()),
        n_good=("category", lambda c: c.isin(GOOD).sum()))
    counts["n_serious"] = counts.n_new + counts.n_more_severe

    # Filings 06 looked at (labeled or not). One with nothing to label barely changed:
    # zero serious changes.
    seen = labels[["ticker", "filing_date"]].drop_duplicates()
    df = (seen.merge(counts.reset_index(), how="left", on=["ticker", "filing_date"])
              .fillna({"n_labeled": 0, "n_new": 0, "n_more_severe": 0,
                       "n_rewording": 0, "n_serious": 0, "n_good": 0})
              .merge(returns, on=["ticker", "filing_date"]))
    df["serious_share"] = np.where(df.n_labeled > 0, df.n_serious / df.n_labeled.clip(lower=1), 0.0)
    # Net tone: +1 = all changes bad news, -1 = all good news, 0 = rewording or balanced.
    df["net_bad_news"] = np.where(df.n_labeled > 0,
                                  (df.n_serious - df.n_good) / df.n_labeled.clip(lower=1), 0.0)
    df["type"] = np.where(df.serious_share >= 0.5, "Mostly new / more severe", "Mostly rewording")
    df["serious_bucket"] = pd.cut(df.n_serious, [-1, 0, 2, 99], labels=["0", "1-2", "3+"])
    # Remove each filing year's average, so the comparison is within the same market year.
    for h in ("3m", "6m"):
        df[f"excess_{h}_vs_year"] = df[f"excess_{h}"] - df.groupby("year")[f"excess_{h}"].transform("mean")
    # Big vs small change score, split at each year's median (like 05 ranks within year).
    big = df.change_score >= df.groupby("year").change_score.transform("median")
    df["amount"] = np.where(big, "Big change", "Small change")

    if len(df) < 20:
        print(f"Only {len(df)} labeled filings so far: results below are just a preview.\n")

    pct = lambda x: f"{x:+.1%}"
    all_labels = labeled.category.value_counts()
    print(f"{len(labeled)} paragraphs labeled across {len(df)} filings:")
    for cat, n in all_labels.items():
        print(f"   {cat:<22} {n:>5}  ({n / len(labeled):.0%})")

    print("\na) Return vs SPY by number of serious changes (new risk + more severe):")
    by_bucket = summarize(df, "serious_bucket")
    print(by_bucket.to_string(formatters={"avg_excess_3m": pct, "avg_excess_6m": pct,
                                          "beat_spy_6m": "{:.0%}".format}))

    print("\nb) Mostly new/more-severe vs mostly rewording:")
    by_type = summarize(df, "type")
    print(by_type.to_string(formatters={"avg_excess_3m": pct, "avg_excess_6m": pct,
                                        "beat_spy_6m": "{:.0%}".format}))
    s, r = df[df.type == "Mostly new / more severe"], df[df.type == "Mostly rewording"]
    for h in ("3m", "6m"):
        diff = s[f"excess_{h}"].mean() - r[f"excess_{h}"].mean()
        print(f"   {h}: serious minus rewording = {pct(diff)}, "
              f"p = {welch(s[f'excess_{h}'], r[f'excess_{h}']):.2f} "
              f"(same-year comparison: p = {welch(s[f'excess_{h}_vs_year'], r[f'excess_{h}_vs_year']):.2f})")

    print("\nc) Spearman correlation with return (negative = more of it, worse returns).")
    print("   'same year' compares each filing only with filings from the same year (the fair test).")
    for col in ("serious_share", "net_bad_news"):
        x_year = df[col] - df.groupby("year")[col].transform("mean")
        for h in ("3m", "6m"):
            ok = df[f"excess_{h}"].notna()
            rho, p = stats.spearmanr(df[col][ok], df[f"excess_{h}"][ok])
            rho_y, p_y = stats.spearmanr(x_year[ok], df[f"excess_{h}_vs_year"][ok])
            print(f"   {col:<14} {h}: rho = {rho:+.3f}, p = {p:.2f}   same year: rho = {rho_y:+.3f}, p = {p_y:.2f}")

    print("\nd) Average 6-month return vs SPY: amount of change x type of change")
    table = df.pivot_table(index="amount", columns="type", values="excess_6m", aggfunc="mean")
    n = df.pivot_table(index="amount", columns="type", values="excess_6m", aggfunc="count")
    print(table.map(pct).astype(str) + "  (n=" + n.astype(int).astype(str) + ")")

    if df.n_good.sum() > 0:
        print("\ne) Good news: filings with at least one 'less severe' or 'removed' risk vs none")
        df["good_news"] = np.where(df.n_good > 0, "Has good-news change", "No good-news change")
        by_good = summarize(df, "good_news")
        print(by_good.to_string(formatters={"avg_excess_3m": pct, "avg_excess_6m": pct,
                                            "beat_spy_6m": "{:.0%}".format}))
        g1, g0 = df[df.n_good > 0], df[df.n_good == 0]
        print(f"   6m: good minus none = {pct(g1.excess_6m.mean() - g0.excess_6m.mean())}, "
              f"same-year p = {welch(g1.excess_6m_vs_year, g0.excess_6m_vs_year):.2f}")

    df.to_csv(config.OUT / f"label_returns{suffix}.csv", index=False)
    results = pd.concat([by_bucket.assign(grouping="serious changes").rename_axis("group"),
                         by_type.assign(grouping="type").rename_axis("group")]).reset_index()
    results.to_csv(config.OUT / f"label_group_results{suffix}.csv", index=False)
    print(f"\nSaved -> outputs/label_returns{suffix}.csv, outputs/label_group_results{suffix}.csv")


if __name__ == "__main__":
    main()
