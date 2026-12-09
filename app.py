"""
app.py - the demo. A small web app on top of the CSV outputs.

Pick a ticker and you see:
  1. Change score by year (how much the Risk Factors were rewritten each year)
  2. The LLM's summary of what's new (if you ran 04_llm_summaries.py)
  3. The most-changed paragraphs, last year vs. this year, side by side,
     with new words highlighted
  4. How the stock did against SPY over the 6 months after the filing
A second tab shows the backtest across all filings, and a third ("Check the AI") lets
you grade a random sample of the LLM's labels yourself and see its accuracy.

Run:  streamlit run app.py
"""
import difflib
import html

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config

st.set_page_config(page_title="10-K What Changed Detector", layout="wide")

# Which sample to show: the 100 large caps or the ~150 small caps (if that run exists).
UNIVERSES = {"Large caps (100 companies)": (config.ROOT / "outputs", config.DATA / "prices.csv"),
             "Small caps ($300M-$2B)": (config.ROOT / "outputs_small", config.DATA / "prices_small.csv")}
available = [k for k, (o, _) in UNIVERSES.items() if (o / "scores.csv").exists()]
universe = st.sidebar.radio("Sample", available) if len(available) > 1 else available[0]
OUT, PRICES_FILE = UNIVERSES[universe]


@st.cache_data
def load(OUT, PRICES_FILE):
    def read(name):
        path = OUT / name
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    prices = pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True)
    # Labels for every filing from 06 (latest prompt version if it exists, else v1)
    all_labels = read("llm_labels_all.csv")
    if all_labels.empty:
        all_labels = read("llm_labels_v1.csv")
    return (read("scores.csv"), read("changed_paragraphs.csv"), read("returns.csv"),
            read("llm_summaries.csv"), read("llm_filing_summaries.csv"), prices, all_labels)


def highlight(new, old):
    """Return new text as HTML with words that aren't in `old` highlighted."""
    a, b = old.split(), new.split()
    out = []
    for tag, _, _, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        chunk = html.escape(" ".join(b[j1:j2]))
        if not chunk:
            continue
        out.append(f"<mark>{chunk}</mark>" if tag in ("replace", "insert") else chunk)
    return " ".join(out)


def box(text):
    return f"<div style='font-size:0.88rem;line-height:1.45'>{text}</div>"


scores, changed, returns, llm_paras, llm_filings, prices, all_labels = load(OUT, PRICES_FILE)

st.title("10-K “What Changed” Detector")
st.caption("How much did a company rewrite its Risk Factors (Item 1A) vs. last year, "
           "what changed, and how did the stock do afterward?")

tab_company, tab_backtest, tab_check = st.tabs(
    ["Company view", "Backtest (all filings)", "Check the AI"])

with tab_company:
    tickers = sorted(scores.ticker.unique())
    ticker = st.selectbox("Ticker", tickers, index=tickers.index("NVDA") if "NVDA" in tickers else 0)
    s = scores[scores.ticker == ticker].merge(
        returns[["ticker", "filing_date", "excess_3m", "excess_6m"]], on=["ticker", "filing_date"])

    # 1. Change score by year -------------------------------------------------
    st.subheader("Change score by filing")
    avg = scores.change_score.mean()
    fig = go.Figure()
    fig.add_bar(x=s.filing_date, y=s.change_score, name="Change score (embeddings)",
                marker_color="#4C78A8",
                customdata=s[["n_changed", "n_removed", "pct_text_changed"]],
                hovertemplate="%{x}<br>change score %{y:.3f}<br>%{customdata[0]} new/changed, "
                              "%{customdata[1]} removed paragraphs<br>"
                              "%{customdata[2]}% of text new or changed<extra></extra>")
    fig.add_hline(y=avg, line_dash="dot", line_color="gray",
                  annotation_text=f"average, all companies ({avg:.3f})")
    fig.update_layout(height=320, margin=dict(t=20, b=10), yaxis_title="0 = identical",
                      xaxis_title="10-K filing date", showlegend=False)
    st.plotly_chart(fig, width="stretch")

    # Pick one filing to look inside ------------------------------------------
    options = list(s.sort_values("filing_date", ascending=False).filing_date)
    default = options.index(s.loc[s.change_score.idxmax(), "filing_date"])
    date = st.selectbox("Look inside the filing from", options, index=default,
                        format_func=lambda d: f"{d}  (change score "
                        f"{s.set_index('filing_date').change_score[d]:.3f})")
    row = s.set_index("filing_date").loc[date]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Change score", f"{row.change_score:.3f}",
              f"{row.change_score - avg:+.3f} vs. average", delta_color="inverse")
    c2.metric("Paragraphs new/changed", int(row.n_changed), f"{int(row.n_removed)} removed",
              delta_color="off")
    c3.metric("Length vs. last year", f"{row.length_change_pct:+.0f}%")
    c4.metric("Excess return, next 6 months",
              "n/a" if pd.isna(row.excess_6m) else f"{row.excess_6m:+.1%}")

    # 2. LLM summary --------------------------------------------------------------
    st.subheader("What changed (LLM summary)")
    f_sum = llm_filings[(llm_filings.ticker == ticker) & (llm_filings.filing_date == date)] \
        if not llm_filings.empty else pd.DataFrame()
    f_lab = all_labels[(all_labels.ticker == ticker) & (all_labels.filing_date == date)
                       & all_labels.category.notna()] if not all_labels.empty else pd.DataFrame()
    if not f_sum.empty:
        st.write(f_sum.overall_summary.iloc[0])
    elif f_lab.empty:
        st.info("No LLM summary for this filing yet. Run `python 04_llm_summaries.py` "
                "(it covers the most-changed filings; add tickers to LLM_EXTRA_TICKERS "
                "in config.py for more).")
    if not f_lab.empty:
        counts = f_lab.category.value_counts()
        st.markdown("**AI labels for the most-changed paragraphs:** " + " · ".join(
            f"{n} {cat}" for cat, n in counts.items()))

    # 3. Side by side ------------------------------------------------------------
    st.subheader("Most-changed paragraphs")
    st.caption("Highlighted = words not in last year's closest paragraph. "
               "Similarity: 1.0 = same meaning, below 0.85 = counted as changed.")
    n = st.slider("How many", 3, 20, 6)
    p = changed[(changed.ticker == ticker) & (changed.filing_date == date) & (changed.words >= 25)]
    p = p.sort_values("similarity").head(n)
    labels = {}
    if not llm_paras.empty:
        lp = llm_paras[(llm_paras.ticker == ticker) & (llm_paras.filing_date == date)]
        labels = {t: (c, sm) for t, c, sm in zip(lp.this_year + lp.last_year_closest,
                                                   lp.category, lp.summary)}
    if not f_lab.empty:   # label only (no summary) from 06, where 04 didn't cover it
        for t, c in zip(f_lab.this_year + f_lab.last_year_closest, f_lab.category):
            labels.setdefault(t, (c, ""))
    for r in p.itertuples():
        kind = "Removed from last year" if r.kind == "removed" else "New or changed this year"
        lab = labels.get(r.this_year + r.last_year_closest)
        title = f"{kind} · similarity {r.similarity:.2f}" + (f" · **{lab[0]}**" if lab else "")
        with st.container(border=True):
            st.markdown(title)
            if lab and lab[1]:
                st.caption(lab[1])
            left, right = st.columns(2)
            left.markdown("**Last year**")
            right.markdown("**This year**")
            if r.kind == "removed":
                left.markdown(box(highlight(r.last_year_closest, r.this_year)), unsafe_allow_html=True)
                right.markdown(box(html.escape(r.this_year)), unsafe_allow_html=True)
            else:
                left.markdown(box(html.escape(r.last_year_closest)), unsafe_allow_html=True)
                right.markdown(box(highlight(r.this_year, r.last_year_closest)), unsafe_allow_html=True)

    # 4. Stock performance afterward -------------------------------------------
    st.subheader("Stock vs. SPY after the filing")
    px_after = prices.loc[prices.index > pd.Timestamp(date), [ticker, config.BENCHMARK]].iloc[:127]
    if len(px_after) < 2:
        st.write("No price data after this filing yet.")
    else:
        growth = (px_after / px_after.iloc[0] - 1) * 100
        fig = px.line(growth, labels={"value": "% since entry", "index": "", "variable": ""})
        fig.update_layout(height=300, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Entry = close of the first trading day after the filing date "
                   "(no lookahead). Up to 126 trading days (~6 months).")

with tab_backtest:
    st.subheader("Do heavily rewritten 10-Ks predict worse returns?")
    st.caption("Each dot is one 10-K. Excess return = stock minus SPY over the 6 months "
               "after the filing.")
    r = returns.dropna(subset=["excess_6m"])
    fig = px.scatter(r, x="change_score", y="excess_6m", color="group", hover_data=["ticker", "filing_date"],
                     labels={"change_score": "Change score", "excess_6m": "6-month excess return"})
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(height=420)
    st.plotly_chart(fig, width="stretch")
    g = pd.read_csv(OUT / "group_results.csv")
    st.dataframe(g.style.format({"avg_change_score": "{:.3f}", "avg_excess_3m": "{:+.1%}",
                                 "avg_excess_6m": "{:+.1%}", "hit_rate_6m": "{:.0%}"}),
                 hide_index=True)
    st.caption("“Lazy Prices” predicts high-change filings (Q5) do worse than low-change "
               "ones (Q1). Use the sidebar to compare large and small caps.")

    lg_path = OUT / "label_group_results.csv"
    if not lg_path.exists():
        lg_path = OUT / "label_group_results_v1.csv"
    if lg_path.exists():
        st.subheader("Does the TYPE of change matter?")
        st.caption("The LLM labeled the 4 most-changed paragraphs of every filing. "
                   "Serious changes = new risk + risk got more severe.")
        lg = pd.read_csv(lg_path)
        st.dataframe(lg[["grouping", "group", "filings", "avg_excess_3m", "avg_excess_6m", "beat_spy_6m"]]
                     .style.format({"avg_excess_3m": "{:+.1%}", "avg_excess_6m": "{:+.1%}",
                                    "beat_spy_6m": "{:.0%}"}), hide_index=True)

with tab_check:
    st.subheader("How accurate is the AI? Grade it yourself")
    st.caption("A fixed random sample of paragraphs the LLM labeled. Pick the label YOU "
               "would give, without seeing the AI's answer. Your answers are saved to "
               "outputs/hand_check.csv; when you're done, the AI's accuracy appears below.")
    N_CHECK = 30
    check_path = OUT / "hand_check.csv"
    pool = changed[(changed.kind == "new_or_changed") & (changed.words >= 25)]
    pool = pool.sort_values("similarity").groupby(["ticker", "filing_date"]).head(
        config.LABEL_ALL_PARAGRAPHS)
    # Leave out the paragraphs used as worked examples in the v2 prompt.
    pool = pool[~(((pool.ticker == "AAPL") & (pool.filing_date == "2019-10-31")) |
                  ((pool.ticker == "PLD") & (pool.filing_date == "2023-02-14")))]
    sample = pool.sample(N_CHECK, random_state=42).reset_index(drop=True)
    graded = pd.read_csv(check_path) if check_path.exists() else pd.DataFrame(
        columns=["ticker", "filing_date", "this_year", "your_label"])
    done_keys = set(graded.this_year)
    todo = sample[~sample.this_year.isin(done_keys)]
    st.progress((len(sample) - len(todo)) / len(sample), text=f"{len(sample) - len(todo)} of {len(sample)} graded")

    if not todo.empty:
        q = todo.iloc[0]
        with st.container(border=True):
            st.markdown(f"**{q.ticker} 10-K filed {q.filing_date}**: this year's paragraph")
            st.markdown(box(html.escape(q.this_year)), unsafe_allow_html=True)
            st.markdown("**Last year's most similar paragraphs**")
            for i, col in enumerate(["last_year_closest", "last_year_2nd", "last_year_3rd"], start=1):
                if col in q and isinstance(q[col], str) and q[col].strip():
                    st.markdown(box(f"[{i}] " + html.escape(q[col])), unsafe_allow_html=True)
        st.caption("New risk = none of last year's paragraphs covers this topic. More severe = "
                   "same topic, but bigger / likelier / already happening. Less severe = same "
                   "topic, but smaller / less likely / resolved. Just rewording = same substance "
                   "(also: moved, or stated more generally).")
        choices = ["new risk", "risk got more severe", "risk got less severe", "just rewording", "not sure"]
        cols = st.columns(len(choices))
        for col, choice in zip(cols, choices):
            if col.button(choice, width="stretch", key=f"btn_{choice}"):
                row = pd.DataFrame([{"ticker": q.ticker, "filing_date": q.filing_date,
                                     "this_year": q.this_year, "your_label": choice}])
                pd.concat([graded, row], ignore_index=True).to_csv(check_path, index=False)
                st.rerun()

    mine = graded[graded.this_year.isin(sample.this_year) & (graded.your_label != "not sure")]
    if todo.empty and not mine.empty:
        st.subheader("Results")
        versions = {"v1 (1 closest paragraph)": "llm_labels_v1.csv",
                    "v2 (3 paragraphs + rules + examples)": "llm_labels_all.csv"}
        rows = []
        for name, file in versions.items():
            path = OUT / file
            if not path.exists():
                continue
            ai = (pd.read_csv(path)[["ticker", "filing_date", "this_year", "category"]]
                  .drop_duplicates(["ticker", "filing_date", "this_year"]))
            m = mine.merge(ai, on=["ticker", "filing_date", "this_year"])
            if m.empty:
                continue
            rows.append({"AI version": name, "paragraphs compared": len(m),
                         "agrees with you": (m.your_label == m.category).mean()})
            with st.expander(f"Details: {name}"):
                st.dataframe(pd.crosstab(m.your_label, m.category, rownames=["You"],
                                         colnames=["AI"]))
                st.dataframe(m[m.your_label != m.category][["ticker", "filing_date", "your_label",
                                                            "category", "this_year"]], hide_index=True)
        if rows:
            st.dataframe(pd.DataFrame(rows).style.format({"agrees with you": "{:.0%}"}),
                         hide_index=True)
        if st.button("Start over (delete my answers)"):
            check_path.unlink(missing_ok=True)
            st.rerun()
