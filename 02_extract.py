"""
02_extract.py - pull Item 1A (Risk Factors) out of each 10-K's HTML.

What it does, in plain terms:
  1. Turns the HTML into plain text, one line per paragraph.
  2. Finds where "Item 1A. Risk Factors" starts and where the next section
     ("Item 1B" or "Item 2") starts. A 10-K mentions these headings several times
     (table of contents, cross-references...), so we try every start/end pair and keep
     the LONGEST span. The real section is pages long; a TOC entry is one line.
  3. Saves the section to data/item1a/<TICKER>_<DATE>.txt
  4. Writes outputs/extracted.csv with word and paragraph counts, plus a flag for
     suspicious extractions (too short or too long) that you should check by hand.

Run:  python 02_extract.py
"""
import gzip
import re
import warnings

import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

import config

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

PARA_MARK = "\u2029"  # Unicode "paragraph separator", never used in filings
BLOCK_TAGS = ["p", "div", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "br"]

# "Item 1A. Risk Factors" written many ways: "ITEM 1A.", "Item 1A —", "Item1A:", ...
START = re.compile(r"^\s*item\s*1a\b[\s.:\-–—]*(risk\s+factors)?", re.I)
END = re.compile(r"^\s*item\s*(1b|1c|2)\b[\s.:\-–—]*", re.I)


def html_to_lines(html):
    """Convert 10-K HTML into a list of clean text lines (roughly one per paragraph)."""
    soup = BeautifulSoup(html, "lxml")
    # Inline-XBRL filings carry a hidden block of machine-readable data: drop it.
    for tag in soup.find_all(["ix:header", "script", "style"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        tag.decompose()
    # Put a paragraph mark after every block element so paragraphs stay separate,
    # while inline pieces (<span>, <font>, <b>) of one paragraph stay together.
    # Newlines typed inside the HTML source mean nothing (older filings wrap
    # sentences every ~80 characters), so they become plain spaces below.
    for tag in soup.find_all(BLOCK_TAGS):
        tag.append(PARA_MARK)
    text = soup.get_text()
    text = text.replace("\xa0", " ").replace("​", "")
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.split(PARA_MARK)]
    return [ln for ln in lines if ln]


def extract_item_1a(lines):
    """Return the Item 1A lines (without the heading), or [] if not found."""
    # A heading is a short line. A long line also counts if it begins with the full
    # "Item 1A. Risk Factors" heading (some filings glue the heading to paragraph 1).
    def is_start(ln):
        m = START.match(ln)
        return m is not None and (len(ln) < 200 or m.group(1) is not None)

    starts = [i for i, ln in enumerate(lines) if is_start(ln)]
    ends = [i for i, ln in enumerate(lines) if END.match(ln) and len(ln) < 200]
    best = (0, None, None)
    for s in starts:
        nxt = [e for e in ends if e > s]
        if not nxt:
            continue
        e = nxt[0]
        words = sum(len(ln.split()) for ln in lines[s:e])
        if words > best[0]:
            best = (words, s, e)
    _, s, e = best
    if s is None:
        return []
    # Keep any paragraph text that was glued onto the heading line.
    leftover = lines[s][START.match(lines[s]).end():].strip()
    return ([leftover] if len(leftover.split()) >= 5 else []) + lines[s + 1:e]


# Fallback for 10-Ks that don't label the section "Item 1A" (Intel, GE, Morgan Stanley...
# use an "annual report" layout with a plain "Risk Factors" heading).
PLAIN_START = re.compile(r"^\s*risk\s+factors\s*$", re.I)
NEXT_SECTION = re.compile(
    r"^\s*(item\s*(1b|1c|2|3|7)\b|unresolved staff comments|properties|legal proceedings|"
    r"cybersecurity|management.s discussion|quantitative and qualitative|selected financial data|"
    r"financial statements|market for (the )?registrant|executive officers|glossary|"
    r"forward.looking statements|supplemental information)", re.I)


def extract_plain_risk_factors(lines):
    """Longest span from a bare 'Risk Factors' heading to the next major section heading."""
    best = (0, None, None)
    for s, ln in enumerate(lines):
        if not PLAIN_START.match(ln):
            continue
        e = next((j for j in range(s + 1, len(lines))
                  if len(lines[j]) < 120 and NEXT_SECTION.match(lines[j])), None)
        if e is None:
            continue
        words = sum(len(x.split()) for x in lines[s:e])
        if words > best[0]:
            best = (words, s, e)
    _, s, e = best
    return [] if s is None else lines[s + 1:e]


def is_junk(line):
    """Page numbers, 'Table of Contents' links and running headers."""
    low = line.lower()
    return (re.fullmatch(r"[\divx\-– ]+", low) is not None
            or low in ("table of contents", "index")
            or re.fullmatch(r".{0,60}\|\s*\d{4} form 10-k\s*\|\s*\d+", low) is not None)


def main():
    filings = pd.read_csv(config.OUT / "filings.csv")
    rows = []
    for f in filings.itertuples():
        out_path = config.TEXT_DIR / f"{f.ticker}_{f.filing_date}.txt"
        if not out_path.exists():
            raw = (config.ROOT / f.html_path).read_bytes()
            html = gzip.decompress(raw) if f.html_path.endswith(".gz") else raw
            all_lines = html_to_lines(html)
            section = extract_item_1a(all_lines)
            if sum(len(x.split()) for x in section) < 2000:   # missed it: try the fallback
                plain = extract_plain_risk_factors(all_lines)
                if sum(len(x.split()) for x in plain) > sum(len(x.split()) for x in section):
                    section = plain
            lines = [ln for ln in section if not is_junk(ln)]
            out_path.write_text("\n".join(lines))
        text = out_path.read_text()
        lines = text.split("\n") if text else []
        n_words = len(text.split())
        n_paras = sum(len(ln.split()) >= config.MIN_PARAGRAPH_WORDS for ln in lines)
        # Item 1A at big companies runs ~5k-25k words. Far outside that = check by hand.
        flag = "CHECK" if n_words < 2000 or n_words > 40000 else ""
        rows.append({"ticker": f.ticker, "filing_date": f.filing_date,
                     "words": n_words, "paragraphs": n_paras, "flag": flag,
                     "text_path": str(out_path.relative_to(config.ROOT))})
        print(f"{f.ticker} {f.filing_date}: {n_words:>6} words, {n_paras:>4} paragraphs {flag}")

    out = pd.DataFrame(rows)
    out.to_csv(config.OUT / "extracted.csv", index=False)
    print(f"\nSaved outputs/extracted.csv. {(out.flag == 'CHECK').sum()} filings flagged for a manual check.")


if __name__ == "__main__":
    main()
