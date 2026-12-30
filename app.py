"""Streamlit interface."""
import json
import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from medical.graph import build_graph, summarise_calls
from medical.report_agent import DISCLAIMER

LAB_COLUMNS = {"test": "str", "value": "float", "unit": "str", "low": "float", "high": "float"}
NAMES = {"orchestrator": "Orchestrator", "image_agent": "Image analysis agent",
         "clinical_agent": "Clinical analysis agent", "lab_agent": "Laboratory analysis agent",
         "research_agent": "Research agent", "verification_agent": "Verification agent",
         "report_agent": "Report agent"}


def describe(node: str, update: dict) -> str:
    """One line about what an agent has just done."""
    if node == "orchestrator":
        return ", ".join(NAMES[name] for name in update["plan"]["agents"]) or "no usable input"
    if node == "image_agent":
        finding = update["image_findings"][0]
        return f"reading {finding['reading']}: {finding['label']}"
    if node == "clinical_agent":
        return f"pneumonia suspected from symptoms: {update['clinical']['pneumonia_suspected']}"
    if node == "lab_agent":
        return f"{sum(row['flag'] in ('LOW', 'HIGH') for row in update['lab_results'])} values out of range"
    if node == "research_agent":
        return f"{len(update['evidence'])} PubMed articles"
    if node == "verification_agent":
        check = update["verification"]
        step = {"image_agent": "requests a second image reading and a targeted search",
                "research_agent": "requests a targeted search",
                "report_agent": "sends the results to the report agent"}[check["next"]]
        return f"conflict: {'yes' if check['conflict'] else 'no'}; {step}"
    return "abstained" if update["report"]["abstained"] else "report ready"


def run_case(inputs: dict) -> dict:
    state, start = {}, time.perf_counter()
    with st.status("Running the agents...", expanded=True) as status:
        for mode, data in build_graph().stream(inputs, stream_mode=["updates", "values"]):
            if mode == "values":
                state = data
                continue
            for node, update in data.items():
                st.write(f"**{NAMES[node]}**: {describe(node, update)}")
        status.update(label="Finished", state="complete", expanded=False)
    return {**state, "latency": time.perf_counter() - start}


def show_report(state: dict):
    report = state["report"]
    st.header("Preliminary educational assessment")
    if report["abstained"]:
        st.warning(report["assessment"] + "\n\n" + "\n".join(f"- {reason}" for reason in report["reasons"]))
    else:
        st.write(report["assessment"])
    st.write(f"**Uncertainty:** {report['uncertainty']}. {report['uncertainty_reason']}")
    for note in state["notes"]:
        st.info(f"Fallback used: {note}")

    st.subheader("Image findings")
    for finding in state.get("image_findings", []):
        st.write(f"**Reading {finding['reading']}:** {finding['label']} "
                 f"(model confidence {finding['confidence']:.0%})")
        st.write("\n".join(f"- {item}" for item in finding["findings"]))
    if not state.get("image_findings"):
        st.write("No X-ray was analysed.")

    st.subheader("Symptoms and history")
    clinical = state.get("clinical")
    if clinical:
        st.write(f"**Symptoms:** {', '.join(clinical['symptoms']) or 'none'}")
        st.write(f"**History:** {', '.join(clinical['history']) or 'none'}")
        for source in clinical["sources"]:
            st.write(f"- Background: [{source['title']}]({source['url']})")
    else:
        st.write("No symptom text was supplied.")

    st.subheader("Laboratory flags")
    if state.get("lab_results"):
        st.dataframe(pd.DataFrame(state["lab_results"]), hide_index=True)
    else:
        st.write("No laboratory values were supplied.")

    st.subheader("Evidence")
    for article in report["evidence"]:
        st.write(f"- [{article['title']}]({article['url']}) ({article['year']}, PMID {article['pmid']}). "
                 f"{article['statement']}")
    if not report["evidence"]:
        st.write("No verified articles.")

    st.subheader("Run metrics")
    metrics = summarise_calls(state["calls"])
    columns = st.columns(3)
    columns[0].metric("Latency", f"{state['latency']:.1f} s")
    columns[1].metric("Tokens", f"{metrics['tokens']:,}")
    success = metrics["tool_success"]
    columns[2].metric("Tool-call success", "n/a" if success is None else f"{success:.0%}")
    with st.expander("All model and tool calls"):
        st.dataframe(pd.DataFrame(state["calls"]), hide_index=True)


st.set_page_config(page_title="Intelligent Medical Assistant")
st.title("Intelligent Medical Assistant")
st.caption(DISCLAIMER)
missing_keys = [key for key in ("GROQ_API_KEY", "GOOGLE_API_KEY") if not os.getenv(key)]
if missing_keys:
    st.error(f"Add {' and '.join(missing_keys)} to the .env file, then restart the app.")
    st.stop()

cases = {case["title"]: case for case in json.loads(Path("data/cases.json").read_text(encoding="utf-8"))}
choice = st.selectbox("Case", ["Enter my own public or synthetic case", *cases],
                      help="The listed cases are synthetic: each pairs a public X-ray with an invented patient.")
case = cases.get(choice, {"image": "", "symptoms": "", "labs": [], "pdf": ""})
image = pdf = None
if choice in cases:
    st.caption("Synthetic scenario. The X-ray and the patient record do not belong to the same person.")
    if case["image"]:
        path = Path("data/images") / case["image"]
        if not path.exists():
            st.error("Run `python prepare_data.py` first to download the X-rays.")
            st.stop()
        image = path.read_bytes()
    if case["pdf"]:
        pdf = (Path("data") / case["pdf"]).read_bytes()
        st.write(f"PDF report: `{case['pdf']}`")
else:
    upload = st.file_uploader("Chest X-ray", type=["png", "jpg", "jpeg"])
    image = upload.getvalue() if upload else None
    upload = st.file_uploader("PDF report", type="pdf")
    pdf = upload.getvalue() if upload else None
if image:
    st.image(image, width=260)
symptoms = st.text_area("Symptoms", case["symptoms"], key=f"symptoms {choice}")
st.write("Laboratory values and their reference ranges")
labs = st.data_editor(pd.DataFrame(case["labs"], columns=list(LAB_COLUMNS)).astype(LAB_COLUMNS),
                      num_rows="dynamic", hide_index=True, key=f"labs {choice}")

if st.button("Run assessment", type="primary"):
    rows = labs.dropna(subset=["test", "value"]).to_dict("records")
    st.session_state["result"] = (choice, run_case({"image": image, "symptoms": symptoms, "labs": rows, "pdf": pdf}))
if "result" in st.session_state and st.session_state["result"][0] == choice:
    show_report(st.session_state["result"][1])
