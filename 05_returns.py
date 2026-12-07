"""
05_returns.py - do heavily-changed 10-Ks predict worse stock returns afterward?

What it does, in plain terms:
  1. Downloads daily prices (adjusted for splits and dividends) for every ticker
     and the benchmark (SPY) from Yahoo Finance, cached to data/prices.csv.
  2. For each filing, "buys" at the close of the first trading day AFTER the
     filing date. Starting the day after avoids lookahead bias: a 10-K filed at
     4:30pm can't be traded on at that day's close.
  3. Measures the stock's return over the next 3 months (63 trading days) and
     6 months (126 trading days), minus SPY's return over the same days
     = "excess return".
  4. Sorts filings into groups by change score (low / middle / high) and compares
     the average excess return of each group, plus a t-test of low vs. high.
  5. Bonus: a "long low-change, short high-change" portfolio return per filing year.

Outputs:
  outputs/returns.csv        one row per filing: change score + forward returns
  outputs/group_results.csv  average excess return by change-score group

With ~80 filings (or ~500 at full scale) expect noisy results that may not be
statistically significant. Report them honestly either way.

Run:  python 05_returns.py
"""
import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats

import config

HORIZONS = {"3m": 63, "6m": 126}  # trading days
# Terciles for a small sample, quintiles (like the paper) once there are enough filings.
def n_groups(n_filings):
    return 5 if n_filings >= 300 else 3
GROUP_NAMES = {3: ["Low change", "Mid change", "High change"],
               5: ["Q1 (low)", "Q2", "Q3", "Q4", "Q5 (high)"]}


def load_prices(tickers):
    """Adjusted daily close prices, one column per ticker. Cached to disk."""
    path = config.DATA / "prices.csv"
    if path.exists():
        prices = pd.read_csv(path, index_col=0, parse_dates=True)
        if set(tickers) <= set(prices.columns):
            return prices
    start = f"{config.FIRST_FILING_YEAR - 1}-01-01"
    data = yf.download(tickers, start=start, auto_adjust=True, progress=False)
    prices = data["Close"].dropna(how="all")
    prices.to_csv(path)
    return prices


def forward_return(series, filing_date, days):
    """Return from the close of the first trading day after filing_date
    to the close `days` trading days later. NaN if not enough history yet."""
    after = series.index[series.index > pd.Timestamp(filing_date)]
    if len(after) <= days:
        return np.nan, None
    start, end = after[0], after[days]
    return series[end] / series[start] - 1, start


def main():
    scores = pd.read_csv(config.OUT / "scores.csv")
    prices = load_prices(sorted(scores.ticker.unique()) + [config.BENCHMARK])
    bench = prices[config.BENCHMARK]

    rows = []
    for s in scores.itertuples():
        row = {"ticker": s.ticker, "filing_date": s.filing_date,
               "change_score": s.change_score, "change_score_tfidf": s.change_score_tfidf}
        for name, days in HORIZONS.items():
            r_stock, start = forward_return(prices[s.ticker].dropna(), s.filing_date, days)
            r_bench, _ = forward_return(bench, s.filing_date, days)
            row["entry_date"] = start.date() if start is not None else row.get("entry_date")
            row[f"ret_{name}"] = r_stock
            row[f"excess_{name}"] = r_stock - r_bench
        rows.append(row)

    df = pd.DataFrame(rows)
    # Groups by change score, ranked WITHIN each filing year (as in Lazy Prices), so a
    # year when every company rewrote (e.g. COVID in 2020-21) doesn't land entirely in
    # the "high change" group.
    N_GROUPS = n_groups(len(df))
    df["year"] = pd.to_datetime(df.filing_date).dt.year
    pct = df.groupby("year").change_score.rank(pct=True)
    df["group"] = pd.cut(pct, [i / N_GROUPS for i in range(N_GROUPS + 1)],
                         labels=GROUP_NAMES[N_GROUPS], include_lowest=True)
    df.to_csv(config.OUT / "returns.csv", index=False)

    print(f"{len(df)} filings, {df.excess_6m.notna().sum()} with a full 6-month window\n")
    table = (df.groupby("group", observed=True)
               .agg(filings=("ticker", "size"),
                    avg_change_score=("change_score", "mean"),
                    avg_excess_3m=("excess_3m", "mean"),
                    avg_excess_6m=("excess_6m", "mean"),
                    hit_rate_6m=("excess_6m", lambda x: (x > 0).mean())))
    table.to_csv(config.OUT / "group_results.csv")
    with pd.option_context("display.float_format", "{:.3f}".format):
        print(table, "\n")

    low, high = GROUP_NAMES[N_GROUPS][0], GROUP_NAMES[N_GROUPS][-1]
    for h in HORIZONS:
        a = df.loc[df.group == low, f"excess_{h}"].dropna()
        b = df.loc[df.group == high, f"excess_{h}"].dropna()
        t, p = stats.ttest_ind(a, b, equal_var=False)
        print(f"{h}: low-change minus high-change = {a.mean() - b.mean():+.2%} "
              f"(t = {t:.2f}, p = {p:.2f})")
        rho, p_rho = stats.spearmanr(df.change_score, df[f"excess_{h}"], nan_policy="omit")
        print(f"    rank correlation of change score with excess return: "
              f"{rho:+.2f} (p = {p_rho:.2f})")

    # Long low-change / short high-change, one bet per filing year.
    ls = (df.groupby("year")
            .apply(lambda g: g.loc[g.group == low, "excess_6m"].mean()
                   - g.loc[g.group == high, "excess_6m"].mean(), include_groups=False)
            .dropna())
    print("\nLong low-change / short high-change, 6-month excess return by filing year:")
    print(ls.map("{:+.1%}".format).to_string())
    print(f"Average: {ls.mean():+.1%} over {len(ls)} years")


if __name__ == "__main__":
    main()
