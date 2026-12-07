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
                                  step and the demo app)

change_score (the main number) = 1 - length-weighted average best-match similarity,
averaged over both directions, so it counts added AND deleted text.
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


def paragraphs(path):
    """Split an Item 1A text file into paragraphs, dropping short header lines."""
    lines = (config.ROOT / path).read_text().split("\n")
    return [ln for ln in lines if len(ln.split()) >= config.MIN_PARAGRAPH_WORDS]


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


def weighted_mean(values, paras):
    """Average where long paragraphs count more than short ones."""
    w = np.array([len(p.split()) for p in paras], dtype=float)
    return float((values * w).sum() / w.sum())


def main():
    docs = pd.read_csv(config.OUT / "extracted.csv").sort_values(["ticker", "filing_date"])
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

        for k in range(1, len(group)):
            prev, cur = group.iloc[k - 1], group.iloc[k]
            old_p, new_p = paragraphs(prev.text_path), paragraphs(cur.text_path)
            old_v = embed(model, f"{ticker}_{prev.filing_date}", old_p)
            new_v = embed(model, f"{ticker}_{cur.filing_date}", new_p)

            fwd_idx, fwd_sim = best_matches(new_p, new_v, old_p, old_v)  # new -> old
            bwd_idx, bwd_sim = best_matches(old_p, old_v, new_p, new_v)  # old -> new

            tfidf_sim = float(cosine_similarity(tf[k - 1], tf[k])[0, 0])
            emb_sim = 0.5 * (weighted_mean(fwd_sim, new_p) + weighted_mean(bwd_sim, old_p))
            changed = fwd_sim < config.CHANGED_THRESHOLD
            removed = bwd_sim < config.CHANGED_THRESHOLD
            new_words = sum(len(p.split()) for p, c in zip(new_p, changed) if c)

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
                "pct_text_changed": round(100 * new_words / max(1, cur.words), 1),
                "change_score_tfidf": round(1 - tfidf_sim, 4),
                "change_score": round(1 - emb_sim, 4),
            })

            for i in np.where(changed)[0]:
                para_rows.append({"ticker": ticker, "filing_date": cur.filing_date,
                                  "kind": "new_or_changed", "similarity": round(float(fwd_sim[i]), 3),
                                  "words": len(new_p[i].split()),
                                  "this_year": new_p[i], "last_year_closest": old_p[fwd_idx[i]]})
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
    pd.DataFrame(para_rows).to_csv(config.OUT / "changed_paragraphs.csv", index=False)
    print(f"\nSaved {len(scores)} scores to outputs/scores.csv and "
          f"{len(para_rows)} paragraphs to outputs/changed_paragraphs.csv")
    print("\nCorrelation between the TF-IDF and embedding change scores:",
          round(scores.change_score.corr(scores.change_score_tfidf), 2))


if __name__ == "__main__":
    main()
