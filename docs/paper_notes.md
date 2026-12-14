# Notes for the paper

Findings and explanations collected while building the project, to use when writing the paper.

## Why the results don't match Lazy Prices (Discussion section)

1. **Post-publication decay (main reason).** Lazy Prices (Cohen, Malloy & Nguyen) tested 1995–2014; the paper became public around 2018 (SSRN; *Journal of Finance* 2020). Our data starts in 2018, after publication. McLean & Pontiff (2016, *Journal of Finance*) found that published return predictors shrink by roughly half after publication as investors trade on them. "Lazy Prices" became a well-known quant signal that data vendors sell, so any easy profit was likely traded away.
2. **Low statistical power.** The paper used thousands of firms over 20 years; we have 240 companies and 1,704 year-over-year comparisons. Small-cap returns are so volatile (std of 6-month excess return about 0.56 vs 0.21 for large caps) that only an effect of about 12 percentage points would be reliably detectable. "Not found" is not "doesn't exist."
3. **Large caps are the hardest place to find it.** Our 100 large caps are among the most-analyzed stocks in the world, so information in a 10-K is priced in quickly. Other replications on the S&P 100 and mega caps also found no effect (see background research).
4. **Method differences.**
   - Similarity: the paper used simple word-overlap measures (cosine on word counts, Jaccard, edit distance, simple similarity); we used sentence embeddings (MiniLM), which treat rewording as "the same" (arguably smarter, but a different measurement).
   - Text: the paper used the whole 10-K and 10-Qs; we used only Item 1A (Risk Factors).
   - Horizon: the paper tracked returns up to 12 months and found they accrue slowly; we used 3 and 6 months.
5. **Noisy period.** 2018–2026 includes COVID, the 2022 rate shock and the AI boom; large market-wide moves drown out small company-specific signals.

Suggested framing: the result doesn't prove the paper wrong; it suggests the signal is weaker today, or too small to detect in 240 companies.

Future work to tell the reasons apart: run the same test on 2010–2017. If the effect appears there but not after 2018, that points to post-publication decay.

## Main results (for the Results section)

- Amount of change, 6-month excess return vs SPY, most-changed minus least-changed quintile: large caps +0.8% (p = 0.74); small caps 0.0% (p = 1.00). Lazy Prices predicts negative numbers; none are significant.
- Type of change (AI labels, prompt v2), "mostly serious" minus "mostly rewording": large caps +0.2% (p = 1.00); small caps +6.4% (p = 0.11), the opposite sign from the theory and not significant.
- The v1 labels' large-cap correlation (p = 0.01) disappeared when comparing within the same year (p = 0.33).

## Change score scale

- Change score = 1 − average similarity of each sentence to its closest sentence in last year's filing (MiniLM embeddings). Deterministic: same input, same score.
- Typical (median): 0.045 large caps, 0.037 small caps. 0.131 is above about 97% of filings.
- Highest: LIN 2019 0.324 (Praxair merger, large); ABTC 2024 0.482 (small, became a different company). Even ABTC, with 99.7% new text, only reached 0.48: risk-factor language is always somewhat similar, so in practice a complete rewrite scores about 0.5, never close to 1.

## How accurate is the AI? (Evaluation section)

- 30 random large-cap paragraphs (fixed seed 42), graded by a stronger model (Claude) as a reference grader, with a one-line reason for each and last year's full 10-K checked where it mattered (`outputs/reference_grades.csv`). Must be described as an LLM reference grader, not a human hand-check, unless Lucas spot-checks them.
- Exact-label agreement: Qwen v1 37% (11/30), Qwen v2 47% (14/30).
- Serious (new risk or more severe) vs. rewording agreement: both 57% (17/30); a coin flip gets 50%.
- Bias: v1 over-calls "new risk" (only 3 of 30 labeled rewording); v2 over-calls "rewording" (21 of 30; "more severe" only 2 times vs 9 in the reference).
- The v2 prompt already contains the rule ("could" → "has" = more severe) and a near-identical worked example, yet Qwen labeled SPGI 2019 ("We experience cyber attacks… on a regular basis", absent from the 2018 10-K) as rewording. The model doesn't reliably follow its own rules: the limit is model size (8B on a home GPU), not the prompt.
- v1 and v2 agree with each other on only 11 of 30, and are right on only 4 of those 11, so model agreement is not a usable confidence signal.
- Example of disagreement: NVDA 2022 crypto-mining paragraph was "new risk" under v1 and "just rewording" under v2 (last year's 10-K mentioned crypto mining in a lawsuit context).
- A rule-based check (new named terms absent from last year's full 10-K, or "could" → "has happened" wording) scored 15/30, no real improvement, and it was designed while looking at the same 30, so it would be lower on fresh data.
- Implication: the "type of change" test is limited by label accuracy close to chance, so its null result is inconclusive. The "amount of change" result doesn't use the AI and is not affected.

## Is the project still valid with Qwen? (address in Methods and Limitations)

Yes. Points to make:

1. **The main result doesn't use Qwen.** "The most-changed 10-Ks didn't do worse" comes only from the change score (MiniLM embeddings, deterministic math) and stock prices. Even a 0%-accurate Qwen wouldn't change it.
2. **Qwen was a deliberate, defensible choice:** free, runs locally (private, no data sent out), and reproducible: anyone can rerun the pipeline without paying for an API. Researchers use small open models for these reasons.
3. **It was tested, not trusted:** measured accuracy (37% → 47% from prompt v1 to v2), found the biases (v1 over-calls "new risk", v2 over-calls "rewording"), and showed that prompt engineering helped but model size is the limit. This answers the course question of how to evaluate AI effectiveness.

What to avoid: claiming the AI test proves that the type of change doesn't matter. With labels around 50% accurate, that test is inconclusive; say so.

Suggested wording: "I used Qwen 8B because it's free, private and reproducible. I didn't just trust it: I checked 30 random labels against a stronger model, and it was right about half the time. So my main finding, that the amount of change didn't predict returns, doesn't depend on the AI. The type-of-change test is limited by the AI's accuracy, and a bigger model is the obvious next step."

## Known limitations

- Paragraph matching cutoff (0.85) can't tell "deleted" from "heavily reworded": about half of the paragraphs counted as removed (1,469 of 3,061) still had a match with similarity ≥ 0.6. The website labels those as rewritten.
- Item 1A extraction sometimes picks up non-risk text (e.g. Intel's non-GAAP divestiture explanation; a garbled SYK 2026 fragment).
- 39 small-cap filings skipped because extraction was flagged (no risk factors, or extremely long filings).
- The highest small-cap change scores are mostly reverse mergers or SPAC-like transformations, which are company makeovers rather than disclosure changes.

## The website (proof of concept)

- Static site in `site/`, built by `08_build_site.py`, hosted on GitHub Pages: https://lucasprocious.github.io/AI-project/site/
- Pages: Home (the finding as two plain-language questions), Latest (newest 10-Ks with big-change flags), Rankings (all 1,704 filings, filters by cap and year), company pages (scores by year, stock vs SPY, exact added and dropped quotes, AI labels), Backtest, Method, Check the AI.
- Data through 2026-11-30.
- Analyst use case: find which companies rewrote their risk factors the most, see exactly what was added or dropped in seconds, and treat the AI label as a rough first guess.
