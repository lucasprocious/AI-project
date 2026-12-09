"""
config.py - settings every script shares.

Change things here (tickers, years, thresholds) instead of inside the scripts.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Universe: start small (10 tickers) to get the pipeline working end to end.
# Later, swap in a bigger list (e.g. top 50-100 S&P 500 names).
# ---------------------------------------------------------------------------
SMALL_TICKERS = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "JPM", "XOM", "JNJ", "TSLA"]

# ~100 large US companies across every sector (current large caps, so the sample has
# survivorship bias: worth a line in the paper's limitations).
LARGE_TICKERS = [
    # Technology
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AVGO", "ORCL", "CRM", "ADBE", "AMD",
    "INTC", "CSCO", "IBM", "QCOM", "TXN", "INTU", "NOW", "AMAT", "MU", "LRCX", "PANW", "ADP",
    # Communication
    "NFLX", "DIS", "CMCSA", "T", "VZ", "TMUS",
    # Consumer
    "AMZN", "TSLA", "WMT", "COST", "HD", "PG", "KO", "PEP", "MCD", "NKE", "SBUX", "LOW",
    "TGT", "PM", "MO", "MDLZ", "CL", "BKNG", "F", "GM",
    # Health care
    "LLY", "UNH", "JNJ", "ABBV", "MRK", "PFE", "TMO", "ABT", "AMGN", "BMY", "GILD", "CVS",
    "MDT", "ISRG", "DHR", "SYK", "CI", "ELV",
    # Financials
    "JPM", "BAC", "WFC", "GS", "MS", "C", "BLK", "SCHW", "AXP", "V", "MA", "BRK-B", "SPGI", "PYPL",
    # Energy
    "XOM", "CVX", "COP", "SLB", "EOG",
    # Industrials
    "GE", "CAT", "BA", "HON", "UPS", "RTX", "LMT", "DE", "UNP", "MMM",
    # Utilities, real estate, materials
    "NEE", "DUK", "SO", "AMT", "PLD", "LIN",
]

# Small-cap sample: ~200 companies worth $300M-$2B, picked by 00_pick_small_caps.py.
# Run any script on it by setting UNIVERSE=small first, e.g.
#     Mac/Linux:   UNIVERSE=small python 05_returns.py
#     PowerShell:  $env:UNIVERSE="small"; python 05_returns.py
UNIVERSE = os.environ.get("UNIVERSE", "large")
_small_file = Path(__file__).parent / "small_cap_tickers.txt"
SMALL_CAP_TICKERS = _small_file.read_text().split() if _small_file.exists() else []

TICKERS = SMALL_CAP_TICKERS if UNIVERSE == "small" else LARGE_TICKERS
# (switch to SMALL_TICKERS for a quick 10-company test run)

# A few tickers moved to a new SEC company ID (CIK) but their 10-Ks were filed
# under the old one. ExxonMobil reorganized into "ExxonMobil Holdings" in 2026.
CIK_OVERRIDES = {"XOM": 34088}

# 10-Ks *filed* in these calendar years (inclusive).
FIRST_FILING_YEAR = 2018
LAST_FILING_YEAR = 2026

# Benchmark for "excess return" (stock return minus this ETF's return).
BENCHMARK = "SPY"

# ---------------------------------------------------------------------------
# SEC EDGAR requires a User-Agent with a name and an email address.
# Put YOUR name and email here, or set the SEC_USER_AGENT environment variable:
#     export SEC_USER_AGENT="Your Name your.email@school.edu"
# ---------------------------------------------------------------------------
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "AI course project research@example.com")
SEC_SLEEP_SECONDS = 0.15  # stay well under the SEC limit of 10 requests/second

# ---------------------------------------------------------------------------
# Change-score settings
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # small, runs on a laptop CPU
MIN_PARAGRAPH_WORDS = 12               # shorter lines are headers/page numbers
CHANGED_THRESHOLD = 0.85               # best-match similarity below this = "new or changed"

# ---------------------------------------------------------------------------
# LLM layer (kept small on purpose: cost + speed)
# ---------------------------------------------------------------------------
# "local"  = free open-source model running on this computer (default; no API key).
#            Qwen2.5-1.5B-Instruct (Apache 2.0, ~3 GB download) runs fine on a CPU,
#            ~20 seconds per paragraph. Bigger = better summaries but needs a GPU.
# "ollama" = a bigger free model in Ollama (ollama.com), using your GPU. qwen3:8b
#            (~5.2 GB) fits a 6 GB card like a GTX 1660 Ti. Setup: install Ollama, then
#            run  ollama pull qwen3:8b
# "claude" = Anthropic API (needs ANTHROPIC_API_KEY and prepaid credit; best quality).
LLM_BACKEND = "ollama"   # "local" = small CPU model, no setup
LOCAL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OLLAMA_MODEL = "qwen3:8b"   # if too slow / out of memory: "qwen2.5:7b"
OLLAMA_URL = "http://localhost:11434"
CLAUDE_MODEL = "claude-opus-5-5"
LLM_TOP_FILINGS = 10          # only the N most-changed filings...
LLM_PARAGRAPHS_PER_FILING = 8 # ...and only their N most-changed paragraphs
LLM_EXTRA_TICKERS = ["NVDA"]       # demo tickers to always include, e.g. ["NVDA"]

# 06_label_all_filings.py: label (no summaries) the N most-changed paragraphs of EVERY
# filing, so 07_label_returns.py can test whether the TYPE of change predicts returns.
LABEL_ALL_PARAGRAPHS = 4

# ---------------------------------------------------------------------------
# Folders (everything is cached to disk so downloads only happen once)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
DATA = ROOT / "data"
RAW_DIR = DATA / "raw"          # original 10-K HTML files
TEXT_DIR = DATA / "item1a"      # extracted Item 1A text, one file per filing
EMB_DIR = DATA / "embeddings"   # cached paragraph embeddings
OUT = ROOT / ("outputs_small" if UNIVERSE == "small" else "outputs")   # CSV results
PRICES_FILE = DATA / ("prices_small.csv" if UNIVERSE == "small" else "prices.csv")

for d in (RAW_DIR, TEXT_DIR, EMB_DIR, OUT):
    d.mkdir(parents=True, exist_ok=True)
