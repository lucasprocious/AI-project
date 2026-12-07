"""
app.py - the demo. A small web app on top of the CSV outputs.

Pick a ticker and you see:
  1. Change score by year (how much the Risk Factors were rewritten each year)
  2. The LLM's summary of what's new (if you ran 04_llm_summaries.py)
  3. The most-changed paragraphs, last year vs. this year, side by side,
     with new words highlighted
  4. How the stock did against SPY over the 6 months after the filing
A second tab shows the backtest across all filings.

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


@st.cache_data
def load():
    def read(name):
        path = config.OUT / name
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    prices = pd.read_csv(config.DATA / "prices.csv", index_col=0, parse_dates=True)
    return (read("scores.csv"), read("changed_paragraphs.csv"), read("returns.csv"),
            read("llm_summaries.csv"), read("llm_filing_summaries.csv"), prices)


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


scores, changed, returns, llm_paras, llm_filings, prices = load()

st.title("10-K “What Changed” Detector")
st.caption("How much did a company rewrite its Risk Factors (Item 1A) vs. last year, "
           "what changed, and how did the stock do afterward?")

tab_company, tab_backtest = st.tabs(["Company view", "Backtest (all filings)"])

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
    if f_sum.empty:
        st.info("No LLM summary for this filing yet. Run `python 04_llm_summaries.py` "
                "(it covers the most-changed filings; add tickers to LLM_EXTRA_TICKERS "
                "in config.py for more).")
    else:
        st.write(f_sum.overall_summary.iloc[0])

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
    for r in p.itertuples():
        kind = "Removed from last year" if r.kind == "removed" else "New or changed this year"
        lab = labels.get(r.this_year + r.last_year_closest)
        title = f"{kind} · similarity {r.similarity:.2f}" + (f" · **{lab[0]}**" if lab else "")
        with st.container(border=True):
            st.markdown(title)
            if lab:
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
    g = pd.read_csv(config.OUT / "group_results.csv")
    st.dataframe(g.style.format({"avg_change_score": "{:.3f}", "avg_excess_3m": "{:+.1%}",
                                 "avg_excess_6m": "{:+.1%}", "hit_rate_6m": "{:.0%}"}),
                 hide_index=True)
    st.caption("“Lazy Prices” predicts high-change filings do worse. With ~80 filings from "
               "10 mega-caps, treat this as a pipeline test, not evidence either way.")
