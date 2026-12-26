"""Streamlit UI with an Ask tab and a Reports tab.

    streamlit run app.py
Runs the graph in-process (no need to start the API separately).
"""
import logging

import streamlit as st

from src.graph import answer
from src.llm import ConfigError
from src.reporting import read_log, record_query, summarize

st.set_page_config(page_title="PolicyPal", page_icon="📄", layout="centered")
st.title("PolicyPal")
st.caption("Self-correcting RAG · LangGraph + LangChain")
# Streamlit's "Press Enter to submit" hint overlaps long questions.
st.html('<style>[data-testid="InputInstructions"] { display: none; }</style>')


def run_query(question: str) -> dict | None:
    stage = st.empty()

    def show(path):
        stage.caption(" → ".join(path))

    try:
        with st.spinner("retrieve → grade → generate"), record_query(question) as rec:
            result = answer(question, on_step=show)
            rec.attach(result)
        return result
    except ConfigError as exc:
        st.error(str(exc))
    except Exception:  # noqa: BLE001
        logging.exception("Query failed")
        st.error("The query failed. Check that your LLM provider is reachable; details are in the terminal.")
    finally:
        stage.empty()
    return None


def show_result(result: dict):
    # Escape $ so amounts like "$500 to $1,000" are not rendered as LaTeX.
    st.markdown(result["answer"].replace("$", r"\$"))
    if result["sources"]:
        st.markdown("**Sources:** " + ", ".join(result["sources"]))
    with st.expander("How it got here"):
        st.markdown(" → ".join(f"`{node}`" for node in result["path"]))
        st.markdown(
            f"Retries: **{result['retries']}** · "
            f"Web fallback: **{'yes' if result['web_used'] else 'no'}** · "
            f"Grounded: **{'yes' if result['grounded'] else 'no'}**"
        )


ask_tab, report_tab = st.tabs(["Ask", "Reports"])

with ask_tab:
    with st.form("ask", border=False):
        q = st.text_input("Ask a question about your documents", placeholder="What is excluded from coverage?")
        submitted = st.form_submit_button("Ask", type="primary")
    if submitted:
        st.session_state.pop("result", None)
        if q.strip():
            st.session_state["result"] = run_query(q.strip())
        else:
            st.warning("Type a question first.")
    if st.session_state.get("result"):
        show_result(st.session_state["result"])

with report_tab:
    rows = read_log()
    if not rows:
        st.info("Ask a few questions, then come back here.")
    else:
        s = summarize(rows)
        c1, c2, c3 = st.columns(3)
        c1.metric("Queries", s["count"], border=True)
        c2.metric("Median latency", f"{s['median_ms'] / 1000:.1f} s", border=True)
        c3.metric("Needed a rewrite", f"{100 * s['rewrites'] / s['count']:.0f}%", border=True)
        st.dataframe(
            [
                {
                    "time (UTC)": r["ts"][:19].replace("T", " "),
                    "question": r["question"],
                    "seconds": round((r.get("latency_ms") or 0) / 1000, 1),
                    "retries": r.get("retries", 0),
                    "web": bool(r.get("web_used")),
                    "grounded": r.get("grounded", True),
                    "error": r.get("error") or "",
                }
                for r in reversed(rows)
            ],
            width="stretch",
            hide_index=True,
        )
        st.caption("Run `python -m scripts.make_report` for a shareable HTML version.")
