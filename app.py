"""Minimal Streamlit UI with an Ask tab and a Reports tab.

    streamlit run app.py
Runs the graph in-process (no need to start the API separately).
"""
import streamlit as st

from src.graph import answer
from src.reporting import record_query, read_log

st.set_page_config(page_title="PolicyPal", page_icon="📄", layout="centered")
st.title("📄 PolicyPal")
st.caption("Self-correcting RAG agent · LangGraph + LangChain")

ask_tab, report_tab = st.tabs(["Ask", "Reports"])

with ask_tab:
    q = st.text_input("Ask a question about your documents")
    if st.button("Ask", type="primary") and q:
        with st.spinner("Thinking (retrieve → grade → generate)…"):
            with record_query(q) as rec:
                result = answer(q)
                rec.attach(result)
        st.markdown("### Answer")
        st.write(result["answer"])
        if result["sources"]:
            st.markdown("**Sources:** " + ", ".join(result["sources"]))
        with st.expander("How it got here"):
            st.write("Path:", " → ".join(result["path"]))
            st.write(
                f"Retries: {result['retries']} · Web fallback: {result['web_used']} · "
                f"Grounded: {result['grounded']}"
            )

with report_tab:
    rows = read_log()
    st.metric("Queries logged", len(rows))
    if rows:
        lats = [r["latency_ms"] for r in rows if r.get("latency_ms")]
        c1, c2, c3 = st.columns(3)
        c1.metric("Median latency", f"{sorted(lats)[len(lats)//2]:.0f} ms" if lats else "—")
        c2.metric("Rewrites", sum(1 for r in rows if r.get("retries", 0) > 0))
        c3.metric("Web fallbacks", sum(1 for r in rows if r.get("web_used")))
        st.dataframe(
            [
                {
                    "time": r["ts"][:19].replace("T", " "),
                    "question": r["question"],
                    "ms": r.get("latency_ms"),
                    "rewrote": r.get("retries", 0) > 0,
                    "web": r.get("web_used"),
                    "grounded": r.get("grounded", True),
                }
                for r in rows[::-1]
            ],
            use_container_width=True,
        )
        st.caption("Run `python -m scripts.make_report` for a shareable HTML version.")
    else:
        st.info("Ask a few questions, then come back here.")
