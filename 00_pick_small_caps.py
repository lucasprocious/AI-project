"""
00_pick_small_caps.py - choose a small-cap universe objectively (no hand-picking).

Why: Lazy Prices says the market misses 10-K changes because investors aren't paying
attention. Big companies have dozens of analysts reading every filing; small ones have
few. So if the effect survives anywhere, it should be in small caps. This builds a
second sample to test that.

What it does, in plain terms:
  1. Reads the SEC's list of every listed company (data/company_tickers.json, which
     01_download.py saves; it's ordered roughly from largest to smallest).
  2. Takes companies ranked 1,500-4,500 (roughly the small-cap zone), drops warrants,
     preferred shares, SPACs ("Acquisition Corp") and duplicate share classes.
  3. Shuffles them with a fixed seed and looks up each one's market cap on Yahoo Finance,
     keeping $300M-$2B (the usual small-cap range) until it has TARGET companies.
  4. Saves the list to small_cap_tickers.txt. Run the pipeline on it with UNIVERSE=small
     (see README).

Limitation (same as the large-cap sample): these are companies that are small caps TODAY,
so firms that went bankrupt or were bought out since 2018 are missing (survivorship bias).

Run:  python 00_pick_small_caps.py
"""
import json
import random
import re

import yfinance as yf

import config

TARGET = 200
MIN_CAP, MAX_CAP = 300e6, 2e9


def main():
    companies = list(json.load(open(config.DATA / "company_tickers.json")).values())
    seen_cik, pool = set(), []
    for c in companies[1500:4500]:
        t, name = c["ticker"], c["title"]
        if c["cik_str"] in seen_cik or not re.fullmatch(r"[A-Z]{1,5}", t):
            continue
        if re.search(r"acquisition|capital corp|\bfund\b|\btrust\b", name, re.I):
            continue   # SPACs, closed-end funds and trusts don't have normal risk factors
        if len(t) == 5 and t[-1] in "WURPQ":
            continue   # warrants, units, rights, preferreds, bankrupt (Q) tickers
        seen_cik.add(c["cik_str"])
        pool.append(t)
    random.Random(42).shuffle(pool)

    chosen = []
    for t in pool:
        try:
            cap = yf.Ticker(t).fast_info["market_cap"]
        except Exception:
            continue
        if cap and MIN_CAP <= cap <= MAX_CAP:
            chosen.append(t)
            print(f"{len(chosen):>3}. {t:<6} ${cap / 1e9:.2f}B", flush=True)
        if len(chosen) >= TARGET:
            break
    (config.ROOT / "small_cap_tickers.txt").write_text("\n".join(sorted(chosen)) + "\n")
    print(f"\nSaved {len(chosen)} tickers to small_cap_tickers.txt")


if __name__ == "__main__":
    main()
