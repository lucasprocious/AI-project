"""
04_llm_summaries.py - have an LLM explain WHAT changed, not just how much.

What it does, in plain terms:
  1. Picks the filings worth explaining: the LLM_TOP_FILINGS most-changed filings
     (by change_score) plus every filing of any LLM_EXTRA_TICKERS (your demo stocks).
  2. For each one, takes only its most-changed paragraphs (lowest best-match
     similarity, at least 25 words, at most LLM_PARAGRAPHS_PER_FILING of them).
  3. Shows the LLM each paragraph next to last year's closest paragraph and asks for:
       - a label: new risk / removed risk / risk got more severe / less severe / just rewording
       - a two-sentence summary
     then a two-sentence summary of the filing's changes overall.
  4. Saves results to outputs/llm_summaries.csv (per paragraph) and
     outputs/llm_filing_summaries.csv (per filing). Filings already summarized are
     skipped, so re-running only does new work.

Three backends (set LLM_BACKEND in config.py):
  "local"  - a free open-source model (Qwen2.5-1.5B-Instruct) run by Python on the CPU.
             No setup, no cost, no data leaves the machine. One paragraph at a time.
  "ollama" - a bigger free model (e.g. qwen2.5:7b) in Ollama, using your GPU. Better
             summaries. Install Ollama from ollama.com, then: ollama pull qwen2.5:7b
  "claude" - Anthropic's API. Best quality; needs ANTHROPIC_API_KEY and credit.

Design choice (worth a sentence in the paper): the LLM never reads whole 10-Ks.
The cheap similarity math picks the ~1% of text that changed, and the LLM only reads
that. This is what makes a small local model (or a cheap API bill) enough.

Run:  python 04_llm_summaries.py
"""
import json
import os
import re
import sys
import time

import pandas as pd

import config

MIN_WORDS = 25  # skip short bullet fragments; they rarely carry a full risk
CATEGORIES = ["new risk", "removed risk", "risk got more severe", "risk got less severe",
              "just rewording"]
CATEGORY_HELP = (
    "- 'new risk': a risk that was not discussed last year\n"
    "- 'removed risk': a risk discussed last year that is gone\n"
    "- 'risk got more severe': same risk, but described as larger, likelier, or already happening\n"
    "- 'risk got less severe': same risk, but described as smaller, less likely, or resolved\n"
    "- 'just rewording': same substance, different wording")
SYSTEM = (
    "You are an equity research analyst reading the Risk Factors section (Item 1A) "
    "of 10-K filings. You compare this year's text with last year's and explain, "
    "plainly and specifically, what changed and why an investor might care. "
    "Base every statement on the text given; do not add outside facts.")


def pick_filings(scores):
    top = scores.nlargest(config.LLM_TOP_FILINGS, "change_score")
    extra = scores[scores.ticker.isin(config.LLM_EXTRA_TICKERS)]
    return pd.concat([top, extra]).drop_duplicates(["ticker", "filing_date"])


def paragraph_text(p):
    """The paragraph and its closest match from the other year, as prompt text."""
    if p.kind == "removed":
        return (f"LAST YEAR (no close match this year): {p.last_year_closest}\n"
                f"CLOSEST PARAGRAPH THIS YEAR: {p.this_year}")
    return f"THIS YEAR: {p.this_year}\nCLOSEST PARAGRAPH LAST YEAR: {p.last_year_closest}"


# ---------------------------------------------------------------------------
# Backend 1: a free open-source model, run locally with Hugging Face transformers
# ---------------------------------------------------------------------------
class LocalLLM:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading {config.LOCAL_MODEL} on {device} (first run downloads ~3 GB) ...")
        self.tok = AutoTokenizer.from_pretrained(config.LOCAL_MODEL)
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(config.LOCAL_MODEL, dtype=dtype).to(device)

    def ask(self, prompt, max_new_tokens=200):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        inputs = self.tok.apply_chat_template(msgs, add_generation_prompt=True,
                                              return_tensors="pt", return_dict=True).to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def label_filing(self, ticker, filing_date, paras):
        """One request per paragraph (small models do better with one thing at a time),
        then one request that turns the paragraph summaries into a filing summary."""
        labels = []
        for p in paras.itertuples():
            prompt = (f"{ticker} 10-K filed {filing_date}. Compare this risk factor paragraph "
                      f"with the closest one from the other year.\n\n{paragraph_text(p)}\n\n"
                      f"Choose one category:\n{CATEGORY_HELP}\n\n"
                      'Answer only with JSON: {"category": "...", "summary": "two sentences: '
                      'what changed and why an investor might care"}')
            labels.append(parse_label(self.ask(prompt), p.kind))
        bullet_list = "\n".join(f"- ({l['category']}) {l['summary']}" for l in labels)
        overall = self.ask(
            f"These are the most important changes in the Risk Factors of {ticker}'s 10-K "
            f"filed {filing_date}:\n{bullet_list}\n\n"
            "Write a two-sentence summary of what changed and why it matters to an investor. "
            "Answer with the two sentences only.", max_new_tokens=120).strip()
        return labels, overall


class OllamaLLM(LocalLLM):
    """Same prompts as LocalLLM, but the model runs in Ollama (ollama.com), which uses
    your GPU and handles bigger models, e.g. qwen2.5:7b on a 6 GB card."""
    def __init__(self):
        import requests
        self.requests = requests
        self.url = config.OLLAMA_URL.rstrip("/") + "/api/chat"
        try:
            tags = requests.get(config.OLLAMA_URL.rstrip("/") + "/api/tags", timeout=5).json()
        except requests.RequestException:
            sys.exit("Can't reach Ollama. Install it from ollama.com, make sure it's running, "
                     f"and run:  ollama pull {config.OLLAMA_MODEL}")
        names = [m["name"] for m in tags.get("models", [])]
        if not any(n == config.OLLAMA_MODEL or n.startswith(config.OLLAMA_MODEL + ":") for n in names):
            sys.exit(f"Ollama doesn't have {config.OLLAMA_MODEL}. Run:  ollama pull {config.OLLAMA_MODEL}\n"
                     f"Models you have: {', '.join(names) or 'none'}")
        print(f"Using {config.OLLAMA_MODEL} in Ollama")

    def ask(self, prompt, max_new_tokens=200):
        body = {"model": config.OLLAMA_MODEL, "stream": False,
                "think": False,  # Qwen3 and other "thinking" models: answer directly
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": prompt}],
                "options": {"temperature": 0, "num_predict": max_new_tokens}}
        r = self.requests.post(self.url, json=body, timeout=600)
        if r.status_code == 400 and "think" in r.text:   # older Ollama or a model without thinking
            body.pop("think")
            r = self.requests.post(self.url, json=body, timeout=600)
        r.raise_for_status()
        text = r.json()["message"]["content"]
        # Some Ollama versions still let "thinking" models write their reasoning
        # inside <think>...</think>: keep only the answer after it.
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def parse_label(text, kind):
    """Pull {"category", "summary"} out of a small model's reply, tolerating extra text."""
    match = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    category = str(data.get("category", "")).lower().strip()
    if category not in CATEGORIES:  # e.g. "New Risk." or a made-up label
        category = next((c for c in CATEGORIES if c in text.lower()), "")
    if kind == "removed" and category == "new risk":
        category = "removed risk"   # the paragraph is last year's; it can't be new
    summary = str(data.get("summary", "")).strip() or text.strip()[:400]
    return {"category": category, "summary": summary}


# ---------------------------------------------------------------------------
# Backend 2: Claude via the Anthropic API (one request per filing)
# ---------------------------------------------------------------------------
class ClaudeLLM:
    def __init__(self):
        if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
            sys.exit("LLM_BACKEND is 'claude' but no ANTHROPIC_API_KEY is set. "
                     "Set one, or use LLM_BACKEND = 'local' in config.py (free).")
        import anthropic
        from typing import List, Literal
        from pydantic import BaseModel

        class ParagraphLabel(BaseModel):
            id: int
            category: Literal["new risk", "removed risk", "risk got more severe",
                              "risk got less severe", "just rewording"]
            summary: str

        class FilingChanges(BaseModel):
            paragraphs: List[ParagraphLabel]
            overall_summary: str

        self.anthropic, self.schema = anthropic, FilingChanges
        self.client = anthropic.Anthropic()

    def label_filing(self, ticker, filing_date, paras):
        blocks = [f"<paragraph id='{i}' kind='{p.kind}'>\n{paragraph_text(p)}\n</paragraph>"
                  for i, p in enumerate(paras.itertuples(), start=1)]
        prompt = (f"Company: {ticker}. 10-K filed {filing_date}. Below are the paragraphs "
                  "of Item 1A that changed most, each with the closest paragraph from the "
                  "other year.\n\n" + "\n".join(blocks) +
                  f"\n\nFor every paragraph id choose one category:\n{CATEGORY_HELP}\n"
                  "Write a two-sentence summary for each paragraph (what changed, why it may "
                  "matter), then a two-sentence overall_summary of the filing's most important changes.")
        response = self.client.beta.messages.parse(
            model=config.CLAUDE_MODEL,
            max_tokens=16000,
            system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_format=self.schema,
            output_config={"effort": "low"},  # a reading task; low effort is plenty
            # If the model declines a request, the API retries it on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise RuntimeError(f"no usable answer (stop_reason={response.stop_reason})")
        by_id = {p.id: p for p in response.parsed_output.paragraphs}
        labels = [{"category": by_id[i].category if i in by_id else "",
                   "summary": by_id[i].summary if i in by_id else ""}
                  for i in range(1, len(paras) + 1)]
        return labels, response.parsed_output.overall_summary


def main():
    scores = pd.read_csv(config.OUT / "scores.csv")
    changed = pd.read_csv(config.OUT / "changed_paragraphs.csv")

    para_path = config.OUT / "llm_summaries.csv"
    filing_path = config.OUT / "llm_filing_summaries.csv"
    done_paras = pd.read_csv(para_path) if para_path.exists() else pd.DataFrame()
    done_filings = pd.read_csv(filing_path) if filing_path.exists() else pd.DataFrame()
    backends = {"local": (LocalLLM, config.LOCAL_MODEL),
                "ollama": (OllamaLLM, config.OLLAMA_MODEL),
                "claude": (ClaudeLLM, config.CLAUDE_MODEL)}
    if config.LLM_BACKEND not in backends:
        sys.exit(f"LLM_BACKEND must be one of {list(backends)}")
    backend_class, model_name = backends[config.LLM_BACKEND]

    # Skip filings this same model already summarized. Filings summarized by a different
    # model get redone, and their old rows replaced.
    already = set()
    if not done_filings.empty:
        same = done_filings[done_filings.get("model", "") == model_name]
        already = set(zip(same.ticker, same.filing_date))

    todo = [f for f in pick_filings(scores).itertuples() if (f.ticker, f.filing_date) not in already]
    if not todo:
        print(f"Every selected filing is already summarized by {model_name}.")
        return
    llm = backend_class()

    for f in todo:
        paras = (changed[(changed.ticker == f.ticker) & (changed.filing_date == f.filing_date)
                         & (changed.words >= MIN_WORDS)]
                 .sort_values("similarity")
                 .head(config.LLM_PARAGRAPHS_PER_FILING))
        if paras.empty:
            continue
        print(f"{f.ticker} {f.filing_date}: {len(paras)} paragraphs ...", flush=True)
        start = time.time()
        try:
            labels, overall = llm.label_filing(f.ticker, f.filing_date, paras)
        except Exception as e:  # one bad filing shouldn't stop the run
            print(f"   failed: {e}. Skipping.")
            continue

        new_paras = [{"ticker": f.ticker, "filing_date": f.filing_date, "kind": p.kind,
                      "similarity": p.similarity, "category": lab["category"],
                      "summary": lab["summary"], "this_year": p.this_year,
                      "last_year_closest": p.last_year_closest, "model": model_name}
                     for p, lab in zip(paras.itertuples(), labels)]
        new_filing = {"ticker": f.ticker, "filing_date": f.filing_date,
                      "change_score": f.change_score, "overall_summary": overall,
                      "model": model_name}
        # Drop this filing's rows from any earlier model, then save after every filing
        # so a long run can be stopped and resumed.
        if not done_filings.empty:
            keep = lambda d: ~((d.ticker == f.ticker) & (d.filing_date == f.filing_date))
            done_paras, done_filings = done_paras[keep(done_paras)], done_filings[keep(done_filings)]
        done_paras = pd.concat([done_paras, pd.DataFrame(new_paras)], ignore_index=True)
        done_filings = pd.concat([done_filings, pd.DataFrame([new_filing])], ignore_index=True)
        done_paras.to_csv(para_path, index=False)
        done_filings.to_csv(filing_path, index=False)
        print(f"   ({time.time() - start:.0f}s) {overall}\n", flush=True)

    print("Done -> outputs/llm_summaries.csv, outputs/llm_filing_summaries.csv")


if __name__ == "__main__":
    main()
