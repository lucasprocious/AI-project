"""
01_download.py - download 10-K filings from SEC EDGAR.

What it does, in plain terms:
  1. Looks up each ticker's CIK (the SEC's ID number for a company).
  2. Asks EDGAR for that company's list of filings and keeps the 10-Ks.
  3. Downloads each 10-K's main HTML document into data/raw/<TICKER>/.
  4. Writes outputs/filings.csv: one row per 10-K (ticker, filing date, file path...).

Files already on disk are skipped, so re-running is fast and doesn't hit the SEC.

Run:  python 01_download.py
"""
import gzip
import json
import time

import pandas as pd
import requests

import config

HEADERS = {"User-Agent": config.SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}


def sec_get(url, timeout=60, tries=4):
    """GET from the SEC, politely (a short pause after each request). Temporary server
    errors (502/503, timeouts) are retried with a growing wait before giving up."""
    for attempt in range(tries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"{r.status_code} from SEC", response=r)
            r.raise_for_status()
            time.sleep(config.SEC_SLEEP_SECONDS)
            return r
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if attempt == tries - 1 or status in (403, 404):
                raise
            time.sleep(5 * (attempt + 1))


def get_json(url):
    return sec_get(url, timeout=30).json()


def ticker_to_cik():
    """The SEC publishes one file mapping every ticker to its CIK. Cache it locally."""
    path = config.DATA / "company_tickers.json"
    if not path.exists():
        path.write_text(json.dumps(get_json("https://www.sec.gov/files/company_tickers.json")))
    rows = json.loads(path.read_text()).values()
    return {row["ticker"]: int(row["cik_str"]) for row in rows}


def list_10ks(cik):
    """Return every 10-K the company filed (form, date, accession number, document name).

    EDGAR's 'submissions' file holds the ~1,000 most recent filings; big companies
    (banks especially) file so much that older 10-Ks sit in extra 'page' files, so we
    read those too.
    """
    sub = get_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
    tables = [sub["filings"]["recent"]]
    for extra in sub["filings"].get("files", []):
        tables.append(get_json(f"https://data.sec.gov/submissions/{extra['name']}"))

    frames = [pd.DataFrame({k: t[k] for k in ("form", "filingDate", "reportDate",
                                               "accessionNumber", "primaryDocument")})
              for t in tables]
    df = pd.concat(frames, ignore_index=True)
    # Keep only original 10-Ks (not amendments like 10-K/A).
    df = df[df["form"] == "10-K"].copy()
    year = pd.to_datetime(df["filingDate"]).dt.year
    return df[(year >= config.FIRST_FILING_YEAR) & (year <= config.LAST_FILING_YEAR)]


def main():
    ciks = ticker_to_cik()
    rows = []
    for ticker in config.TICKERS:
        cik = config.CIK_OVERRIDES.get(ticker, ciks.get(ticker))
        if cik is None:
            print(f"{ticker}: not found in SEC ticker list, skipping")
            continue
        try:
            filings = list_10ks(cik)
        except requests.RequestException as e:
            print(f"{ticker}: could not list filings ({e}), skipping")
            continue
        print(f"{ticker} (CIK {cik}): {len(filings)} 10-Ks")

        folder = config.RAW_DIR / ticker
        folder.mkdir(exist_ok=True)
        for f in filings.itertuples():
            # Saved gzip-compressed: 10-K HTML shrinks ~10x, which matters at 900 filings.
            path = folder / f"{f.filingDate}.htm.gz"
            plain = folder / f"{f.filingDate}.htm"
            if plain.exists() and not path.exists():   # from an older run: compress it
                path.write_bytes(gzip.compress(plain.read_bytes()))
                plain.unlink()
            if not path.exists():
                acc = f.accessionNumber.replace("-", "")
                url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{f.primaryDocument}"
                try:
                    r = sec_get(url)
                except requests.RequestException as e:   # one missing file shouldn't stop the run
                    print(f"   {f.filingDate}: download failed ({e}), skipping")
                    continue
                path.write_bytes(gzip.compress(r.content))
                print(f"   downloaded {f.filingDate}  ({len(r.content) / 1e6:.1f} MB)")
            rows.append({"ticker": ticker, "cik": cik, "filing_date": f.filingDate,
                         "period": f.reportDate, "accession": f.accessionNumber,
                         "html_path": str(path.relative_to(config.ROOT))})

    out = pd.DataFrame(rows).sort_values(["ticker", "filing_date"])
    out.to_csv(config.OUT / "filings.csv", index=False)
    print(f"\nSaved {len(out)} filings to outputs/filings.csv")


if __name__ == "__main__":
    main()
