"""
03_scores.py - measure how much each 10-K's Risk Factors changed vs. last year.

What it does, in plain terms. For every company, it compares each year's Item 1A
with the previous year's, three ways:

  1. TF-IDF cosine (the baseline, close to the "Lazy Prices" paper's approach).
     Each document becomes a vector of word weights; cosine similarity says how much
     the word usage overlaps. 1 = same words, 0 = nothing in common.

  2. Sentence embeddings (the upgrade). A small neural network (all-MiniLM-L6-v2)
     turns each paragraph into a 384-number vector that captures its MEANING, so
     "supply chain disruptions" and "interruptions to our suppliers" end up close
     even though the words differ.

  3. Paragraph matching. Each paragraph this year is matched to its most similar
     paragraph last year. If the best match is weak (similarity < 0.85), the
     paragraph is "new or changed". Last year's paragraphs with no good match this
     year are "removed".

Outputs:
  outputs/scores.csv              one row per filing (vs. the prior year's filing)
  outputs/changed_paragraphs.csv  every new/changed/removed paragraph, with its
                                  closest match from the other year (feeds the LLM
                                  step and the demo app); new/changed paragraphs also
                                  get last year's 2nd and 3rd closest paragraphs

change_score (the main number) is computed on SENTENCES: match every sentence this year
to its closest sentence last year (and the reverse); change_score = 1 - length-weighted
average best-match similarity, averaged over both directions, so it counts added AND
deleted text. Sentences, not paragraphs, because paragraph breaks in EDGAR HTML depend on
typesetting and jump around between years.
0 = identical, higher = more rewritten.

Run:  python 03_scores.py
"""
import re

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config


def merged_lines(path):
    """Read an Item 1A file and glue back lines that were broken mid-sentence.

    Some filings' HTML puts every printed line in its own block, so one paragraph
    arrives as 5 fragments. A line that doesn't end in punctuation continues on the
    next line (unless the next line starts a bullet)."""
    out = []
    for ln in (config.ROOT / path).read_text().split("\n"):
        if out and not re.search(r"[.!?:;\"\u201d')]\s*$", out[-1]) and not re.match(r"^[\u2022\u25cf\u25aa\-\u2013]", ln):
            out[-1] += " " + ln
        else:
            out.append(ln)
    return out


def paragraphs(path):
    """Paragraphs (for display and the LLM), dropping short header lines."""
    return [ln for ln in merged_lines(path) if len(ln.split()) >= config.MIN_PARAGRAPH_WORDS]


def sentences(path):
    """Sentences (for the change score). Paragraph breaks in EDGAR HTML depend on how
    each filing was typeset and jump around from year to year; sentence boundaries
    don't, so the score is computed on sentences."""
    text = " ".join(merged_lines(path))
    parts = re.split(r"(?<=[.!?;])\s+(?=[A-Z\u2022\u201c\"(])", text)
    return [p.strip() for p in parts if len(p.split()) >= 6]


def normalize(p):
    """Lowercase, strip punctuation and numbers so trivial edits (a year 2023 -> 2024)
    don't count as a change in the exact-match check."""
    return re.sub(r"[^a-z ]+", "", p.lower()).strip()


def embed(model, key, paras):
    """Embed paragraphs once and cache them to disk (this is the slow part)."""
    path = config.EMB_DIR / f"{key}.npy"
    if path.exists():
        cached = np.load(path)
        if len(cached) == len(paras):
            return cached
    vecs = model.encode(paras, batch_size=64, normalize_embeddings=True,
                        show_progress_bar=False)
    np.save(path, vecs)
    return vecs


def best_matches(new_paras, new_vecs, old_paras, old_vecs):
    """For each new paragraph: index and similarity of its closest old paragraph.
    Paragraphs that are identical after normalizing get similarity 1.0 exactly."""
    sims = new_vecs @ old_vecs.T          # cosine similarity (vectors are normalized)
    best_idx = sims.argmax(axis=1)
    best_sim = sims.max(axis=1)
    old_norm = {normalize(p): i for i, p in enumerate(old_paras)}
    for i, p in enumerate(new_paras):
        j = old_norm.get(normalize(p))
        if j is not None:
            best_idx[i], best_sim[i] = j, 1.0
    return best_idx, np.clip(best_sim, 0, 1)


def runner_up_matches(new_vecs, old_vecs, best_idx, n=2):
    """For each new paragraph: indexes of its 2nd, 3rd, ... closest old paragraphs.
    Shown to the LLM so it can tell a truly new risk from one that moved or was split
    (the single closest paragraph is sometimes about something else)."""
    order = np.argsort(-(new_vecs @ old_vecs.T), axis=1)
    return [[j for j in row if j != best][:n] for row, best in zip(order[:, :n + 1], best_idx)]


def weighted_mean(values, paras):
    """Average where long paragraphs count more than short ones."""
    w = np.array([len(p.split()) for p in paras], dtype=float)
    return float((values * w).sum() / w.sum())


def main():
    docs = pd.read_csv(config.OUT / "extracted.csv").sort_values(["ticker", "filing_date"])
    # Leave out extractions that 02_extract.py flagged (section missing or overran).
    flagged = docs.flag.fillna("") == "CHECK"
    print(f"Skipping {flagged.sum()} flagged filings: "
          + ", ".join(sorted(docs[flagged].ticker.unique())))
    docs = docs[~flagged]
    print(f"Loading embedding model {config.EMBEDDING_MODEL} ...")
    model = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")

    score_rows, para_rows = [], []
    for ticker, group in docs.groupby("ticker"):
        group = group.reset_index(drop=True)
        texts = [(config.ROOT / p).read_text() for p in group.text_path]

        # TF-IDF is fit on all of this company's filings, so rare-for-this-company
        # words get more weight.
        tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=1)
        tf = tfidf.fit_transform(texts)

        if len(group) < 2:
            continue
        for k in range(1, len(group)):
            prev, cur = group.iloc[k - 1], group.iloc[k]
            # Only compare consecutive annual reports (skip gaps left by flagged filings).
            gap_days = (pd.Timestamp(cur.filing_date) - pd.Timestamp(prev.filing_date)).days
            if gap_days > 450:
                continue
            # 1) Change score, on sentences.
            old_s, new_s = sentences(prev.text_path), sentences(cur.text_path)
            old_sv = embed(model, f"{ticker}_{prev.filing_date}_sent", old_s)
            new_sv = embed(model, f"{ticker}_{cur.filing_date}_sent", new_s)
            _, s_fwd = best_matches(new_s, new_sv, old_s, old_sv)   # new -> old
            _, s_bwd = best_matches(old_s, old_sv, new_s, new_sv)   # old -> new
            emb_sim = 0.5 * (weighted_mean(s_fwd, new_s) + weighted_mean(s_bwd, old_s))
            new_words = sum(len(x.split()) for x, v in zip(new_s, s_fwd)
                            if v < config.CHANGED_THRESHOLD)
            tfidf_sim = float(cosine_similarity(tf[k - 1], tf[k])[0, 0])

            # 2) Which paragraphs changed, for the demo app and the LLM.
            old_p, new_p = paragraphs(prev.text_path), paragraphs(cur.text_path)
            old_v = embed(model, f"{ticker}_{prev.filing_date}", old_p)
            new_v = embed(model, f"{ticker}_{cur.filing_date}", new_p)
            fwd_idx, fwd_sim = best_matches(new_p, new_v, old_p, old_v)
            bwd_idx, bwd_sim = best_matches(old_p, old_v, new_p, new_v)
            changed = fwd_sim < config.CHANGED_THRESHOLD
            runners = runner_up_matches(new_v, old_v, fwd_idx)
            removed = bwd_sim < config.CHANGED_THRESHOLD

            score_rows.append({
                "ticker": ticker,
                "filing_date": cur.filing_date,
                "prev_filing_date": prev.filing_date,
                "words": cur.words,
                "prev_words": prev.words,
                "length_change_pct": round(100 * (cur.words / prev.words - 1), 1),
                "tfidf_similarity": round(tfidf_sim, 4),
                "embedding_similarity": round(emb_sim, 4),
                "n_paragraphs": len(new_p),
                "n_changed": int(changed.sum()),
                "n_removed": int(removed.sum()),
                "pct_text_changed": round(100 * new_words / max(1, sum(len(x.split()) for x in new_s)), 1),
                "change_score_tfidf": round(1 - tfidf_sim, 4),
                "change_score": round(1 - emb_sim, 4),
            })

            for i in np.where(changed)[0]:
                para_rows.append({"ticker": ticker, "filing_date": cur.filing_date,
                                  "kind": "new_or_changed", "similarity": round(float(fwd_sim[i]), 3),
                                  "words": len(new_p[i].split()),
                                  "this_year": new_p[i], "last_year_closest": old_p[fwd_idx[i]],
                                  "last_year_2nd": old_p[runners[i][0]] if len(runners[i]) > 0 else "",
                                  "last_year_3rd": old_p[runners[i][1]] if len(runners[i]) > 1 else ""})
            for i in np.where(removed)[0]:
                para_rows.append({"ticker": ticker, "filing_date": cur.filing_date,
                                  "kind": "removed", "similarity": round(float(bwd_sim[i]), 3),
                                  "words": len(old_p[i].split()),
                                  "this_year": new_p[bwd_idx[i]], "last_year_closest": old_p[i]})

            s = score_rows[-1]
            print(f"{ticker} {cur.filing_date}: change={s['change_score']:.3f} "
                  f"tfidf_change={s['change_score_tfidf']:.3f} "
                  f"changed paras={s['n_changed']:>3} removed={s['n_removed']:>3}")

    scores = pd.DataFrame(score_rows)
    scores.to_csv(config.OUT / "scores.csv", index=False)
    # Keep the 25 most-changed paragraphs of each kind per filing: nothing downstream uses
    # more (the app shows up to 20, the LLM steps 4-8), and it keeps the file small enough
    # for GitHub.
    paras = (pd.DataFrame(para_rows).sort_values("similarity")
             .groupby(["ticker", "filing_date", "kind"]).head(25)
             .sort_values(["ticker", "filing_date", "kind", "similarity"]))
    paras.to_csv(config.OUT / "changed_paragraphs.csv", index=False)
    print(f"\nSaved {len(scores)} scores to outputs/scores.csv and "
          f"{len(paras)} paragraphs to outputs/changed_paragraphs.csv")
    print("\nCorrelation between the TF-IDF and embedding change scores:",
          round(scores.change_score.corr(scores.change_score_tfidf), 2))


if __name__ == "__main__":
    main()
