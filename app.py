"""Demo local em Streamlit.  Uso:  streamlit run app.py"""
import json

import pandas as pd
import streamlit as st

from core import RESULTS_DIR, THETA, Cascade

st.set_page_config(page_title="Cascata local de sentimento", layout="wide")
st.title("Cascata local de sentimento (PT) com ABSA e ironia")


@st.cache_resource
def get_cascade():
    return Cascade()


tab1, tab2 = st.tabs(["Analisar texto", "Resultados da avaliação"])

with tab1:
    theta = st.slider("Limiar θ (abaixo disto escala para o LLM)", 0.40, 0.99, THETA, 0.01)
    text = st.text_area("Texto", height=120, placeholder="Escreve um comentário, tweet, notícia...")
    if st.button("Analisar") and text.strip():
        with st.spinner("A analisar..."):
            r = get_cascade().predict(text, theta=theta)
        c1, c2, c3 = st.columns(3)
        c1.metric("Sentimento", r.label)
        c2.metric("Decidido por", "Tier 2 (LLM)" if r.tier == 2 else "Tier 1 (classificador)")
        c3.metric("Latência", f"{r.latency_ms:.0f} ms")
        st.caption(f"Confiança do Tier 1: {r.confidence:.2f}")
        st.bar_chart(pd.Series(r.tier1_probs, name="Tier 1"))
        if r.llm:
            st.subheader("Análise do LLM local")
            st.write(r.llm.get("analysis", ""))
            st.write("Ironia detetada:", "sim" if r.llm.get("irony") else "não")
            if r.llm.get("aspects"):
                st.table(pd.DataFrame(r.llm["aspects"]))
            with st.expander("JSON bruto"):
                st.json(r.llm)

with tab2:
    metric_files = sorted(RESULTS_DIR.glob("metrics_*.json"))
    if not metric_files:
        st.info("Ainda não há resultados. Corre: python run.py sentiment --dataset pt --n 300")
    for mpath in metric_files:
        tag = mpath.stem.replace("metrics_", "")
        m = json.loads(mpath.read_text(encoding="utf-8"))
        st.subheader(f"Dataset: {tag}")
        a, b, c = st.columns(3)
        a.metric("F1 macro, só Tier 1", f"{m['tier1_only']['macro_f1']:.3f}")
        b.metric("F1 macro, só LLM", f"{m['llm_only']['macro_f1']:.3f}")
        c.metric(
            f"F1 macro, cascata (θ={m['cascade_default']['theta']})",
            f"{m['cascade_default']['macro_f1']:.3f}",
            f"{m['cascade_default']['escalation_rate'] * 100:.0f}% escalados",
        )
        sweep = RESULTS_DIR / f"sweep_{tag}.csv"
        if sweep.exists():
            st.dataframe(pd.read_csv(sweep).round(3))
        for img in (f"f1_vs_theta_{tag}.png", f"cost_vs_theta_{tag}.png"):
            if (RESULTS_DIR / img).exists():
                st.image(str(RESULTS_DIR / img))
