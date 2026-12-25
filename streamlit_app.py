"""Streamlit dashboard for the Plant Disease Uncertainty Assistant."""
import io, json
from pathlib import Path
import pandas as pd
import streamlit as st
from model import predict, quality
from reasoner import KNOWLEDGE, RELIABILITY, assess, report
from test_cases import CASES, run

st.set_page_config(page_title="Plant Disease Uncertainty Assistant", page_icon="🌿", layout="wide")
st.title("🌿 Plant Disease Uncertainty Assistant")
st.warning("Educational KRR demo. This is not an agricultural diagnosis.")

nice = lambda s: s.replace("_", " ") if s else "none"

with st.sidebar:
    st.header("Input")
    crop = st.selectbox("Crop", ["tomato", "potato", "other"])
    source = st.selectbox("Observer", list(RELIABILITY), index=1)
    upload = st.file_uploader("Upload a tomato leaf photo", type=["jpg", "jpeg", "png"])
    samples = sorted(p.name for p in Path("samples").glob("*.jpg"))
    sample = st.selectbox("...or pick a held-out sample", ["none"] + samples)

assess_tab, test_tab, model_tab, rules_tab = st.tabs(
    ["Assessment", "Test cases", "Model performance", "Knowledge base"])

with assess_tab:
    left, right = st.columns([1, 2])
    data = upload.getvalue() if upload else (
        Path("samples", sample).read_bytes() if sample != "none" else None)
    probs, issues = None, []
    with left:
        if data:
            try:
                probs = predict(io.BytesIO(data))
                issues = quality(io.BytesIO(data))
                st.image(data, width="stretch")
            except OSError:
                st.error("That file could not be read as an image.")
        else:
            st.info("No photo yet. Upload one or pick a sample.")
    with right:
        st.subheader("Field observations")
        cols = st.columns(2)
        obs = {}
        for i, (name, _, why) in enumerate(KNOWLEDGE.values()):
            choice = cols[i % 2].radio(nice(name).capitalize(), ["Unknown", "Yes", "No"],
                                       horizontal=True, help=why, key=name)
            obs[name] = {"Yes": True, "No": False}.get(choice)

    r = assess(probs, obs, source, crop, issues)
    st.divider()
    a, b, c = st.columns(3)
    a.metric("Status", r["status"])
    b.metric("Leading label", nice(r["leading"]))
    top = r["scores"].get(r["leading"])
    c.metric("Score (uncalibrated)", f"{top:.0%}" if top is not None else "n/a")
    if r["scores"]:
        st.bar_chart(pd.DataFrame({"score": r["scores"].values()},
                                  index=[nice(k) for k in r["scores"]]), horizontal=True)
    st.subheader("Evidence table")
    if r["evidence"]:
        st.dataframe(pd.DataFrame(r["evidence"], columns=["Rule", "Evidence", "Weight", "Meaning"]),
                     hide_index=True, width="stretch")
    else:
        st.write("No evidence used.")
    for x in r["requests"]:
        st.info("Next: " + x)
    for x in r["review"]:
        st.error("Human review: " + x)
    st.download_button("Download this log", report(r), "assessment_log.txt")

with test_tab:
    table = []
    for i, (name, args, status, lead) in enumerate(CASES, 1):
        res, ok = run(args, status, lead)
        table.append([f"TC{i:02d}", name, status, res["status"], "PASS" if ok else "FAIL"])
    st.metric("Passed", f"{sum(t[-1] == 'PASS' for t in table)}/{len(table)}")
    st.dataframe(pd.DataFrame(table, columns=["ID", "Scenario", "Expected", "Actual", "Result"]),
                 hide_index=True, width="stretch")
    st.caption("These use fixed model probabilities and check rule behaviour only.")

with model_tab:
    m = json.loads(Path("metrics.json").read_text())
    st.metric(f"Image model accuracy ({m['n']} test images)", f"{m['accuracy']:.1%}")
    names = [nice(x) for x in m["labels"]]
    st.subheader("Per-class results")
    st.dataframe(pd.DataFrame([m["report"][x] for x in m["labels"]], index=names).round(3),
                 width="stretch")
    st.subheader("Confusion matrix (rows: true, columns: predicted)")
    st.dataframe(pd.DataFrame(m["matrix"], index=names, columns=names), width="stretch")

with rules_tab:
    st.dataframe(pd.DataFrame(
        [[rid, nice(n), why, ", ".join(f"{nice(k)} ×{v}" for k, v in lrs.items())]
         for rid, (n, lrs, why) in KNOWLEDGE.items()],
        columns=["Rule", "Observation", "Meaning", "Likelihood weights"]),
        hide_index=True, width="stretch")
    st.markdown("**R12–R18:** observer reliability, image weight, confidence thresholds, "
                "conflict, weak evidence, unsupported crop, human review.")
    st.caption("Weights are hand-assigned for illustration. The image model cannot reject "
               "non-leaf photos or diseases outside its four labels.")
