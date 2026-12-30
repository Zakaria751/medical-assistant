import csv
import json
import time
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
import requests
from sklearn.metrics import f1_score

from medical import llm
from medical.baseline import run_baseline
from medical.graph import build_graph, summarise_calls
from medical.image_agent import analyse_image
from medical.tools import pubmed_request, read_pdf_report

llm.use_cache = False
RESULTS = Path("results")
IMAGE_PAUSE, CASE_PAUSE = 5, 60  # seconds between calls, to respect the free-tier limits


def load(name: str) -> dict:
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save(name: str, data: dict):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def image_f1(true: list, predicted: list) -> float:
    return f1_score(true, predicted, labels=["normal", "pneumonia"], average="macro", zero_division=0)


def lab_accuracy(expected: dict, flags: dict) -> tuple[int, int]:
    return sum(flags.get(test) == flag for test, flag in expected.items()), len(expected)


def citation_correctness(citations: list[dict]) -> tuple[int, int]:
    ids = [c["pmid"].strip() for c in citations if c["pmid"].strip().isdigit()]
    records = {}
    if ids:
        records = pubmed_request("esummary.fcgi", id=",".join(ids), retmode="json").json().get("result", {})
    correct = 0
    for citation in citations:
        real = records.get(citation["pmid"].strip(), {}).get("title", "")
        correct += SequenceMatcher(None, real.lower(), citation["title"].lower()).ratio() >= 0.8
    return correct, len(citations)


def evaluate_images():
    done = load("images.json")
    with open("data/labels.csv", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        if row["file"] in done:
            continue
        finding = analyse_image((Path("data/images") / row["file"]).read_bytes(), [])
        done[row["file"]] = {"true": row["label"], "predicted": finding.label}
        save("images.json", done)
        print(f"{row['file']}: {finding.label}")
        time.sleep(IMAGE_PAUSE)
    true, predicted = [r["true"] for r in done.values()], [r["predicted"] for r in done.values()]
    print(f"\nImage classification macro F1 on {len(done)} labeled images: {image_f1(true, predicted):.2f}\n")


def run_agents(case, image, pdf) -> dict:
    start = time.perf_counter()
    state = build_graph().invoke({"image": image, "symptoms": case["symptoms"], "labs": case["labs"], "pdf": pdf})
    latency = time.perf_counter() - start
    if state["notes"]:
        raise llm.ModelUnavailable("; ".join(state["notes"]))
    findings = state.get("image_findings", [])
    return {"latency": latency, "calls": state["calls"], "abstained": state["report"]["abstained"],
            "image_label": findings[-1]["label"] if findings else "",
            "flags": {row["test"]: row["flag"] for row in state.get("lab_results", [])},
            "citations": state["report"]["evidence"]}


def run_single_agent(case, image, pdf) -> dict:
    symptoms, labs = case["symptoms"], case["labs"]
    if pdf:
        content = read_pdf_report.invoke({"pdf": pdf})
        symptoms, labs = content["text"], content["labs"]
    calls, start = [], time.perf_counter()
    result = run_baseline(image, symptoms, labs, calls)
    return {"latency": time.perf_counter() - start, "calls": calls, "abstained": result.abstain,
            "image_label": result.image_label if image else "",
            "flags": {item.test: item.flag for item in result.lab_flags},
            "citations": [item.model_dump() for item in result.citations]}


def score(name: str, runs: dict, cases: list[dict]) -> dict:
    labs = [lab_accuracy(case["expected_flags"], runs[case["id"]]["flags"]) for case in cases]
    cited = [citation_correctness(runs[case["id"]]["citations"]) for case in cases]
    calls = [summarise_calls(runs[case["id"]]["calls"]) for case in cases]
    tool_calls = sum(item["tool_calls"] for item in calls)
    with_image = [case for case in cases if case["image"]]
    incomplete = [case for case in cases if case["expected_abstain"]]
    total_cited = sum(total for _, total in cited)
    return {
        "System": name,
        "Image F1 (cases)": image_f1([case["image"].split("_")[0] for case in with_image],
                                     [runs[case["id"]]["image_label"] for case in with_image]),
        "Lab flag accuracy": sum(ok for ok, _ in labs) / sum(total for _, total in labs),
        "Citation correctness": sum(ok for ok, _ in cited) / total_cited if total_cited else None,
        "Abstention on incomplete/conflict cases":
            sum(runs[case["id"]]["abstained"] for case in incomplete) / len(incomplete),
        "Correct abstain decision (all cases)":
            sum(runs[case["id"]]["abstained"] == case["expected_abstain"] for case in cases) / len(cases),
        "Mean latency (s)": sum(runs[case["id"]]["latency"] for case in cases) / len(cases),
        "Mean tokens": sum(item["tokens"] for item in calls) / len(cases),
        "Tool-call success rate": sum(item["tool_success"] * item["tool_calls"] for item in calls
                                      if item["tool_calls"]) / tool_calls if tool_calls else None,
    }


def evaluate_cases():
    cases = json.loads(Path("data/cases.json").read_text(encoding="utf-8"))
    systems = {"Multi-agent": ("agents.json", run_agents), "Single-agent baseline": ("baseline.json", run_single_agent)}
    table = []
    for name, (file, run) in systems.items():
        done = load(file)
        for case in cases:
            if case["id"] in done:
                continue
            image = (Path("data/images") / case["image"]).read_bytes() if case["image"] else None
            pdf = (Path("data") / case["pdf"]).read_bytes() if case["pdf"] else None
            done[case["id"]] = run(case, image, pdf)
            save(file, done)
            print(f"{name} {case['id']}: abstained={done[case['id']]['abstained']}")
            time.sleep(CASE_PAUSE if run is run_agents else IMAGE_PAUSE)
        table.append(score(name, done, cases))
    result = pd.DataFrame(table).set_index("System").T
    result.to_csv(RESULTS / "comparison.csv")
    print("\n" + result.to_string(float_format="%.2f", na_rep="n/a"))


if __name__ == "__main__":
    try:
        evaluate_images()
        evaluate_cases()
    except (llm.ModelUnavailable, requests.RequestException) as error:
        print(f"\nStopped: {error}\nFinished items are saved. Check your keys, limits and connection, then run the script again.")
