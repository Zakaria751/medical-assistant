# Intelligent Medical Assistant

A multi-agent system that reads a pediatric chest X-ray, symptom text, laboratory values and PDF reports, and writes a
preliminary **educational** assessment with evidence and uncertainty. It is not a clinical diagnosis.

Built with LangGraph, LangChain and Streamlit. All models are online: Groq GPT-OSS for text and Gemini Flash for images.

## Run

Python 3.11 or newer. In the VS Code terminal on Windows:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
```

Write `GROQ_API_KEY` and `GOOGLE_API_KEY` in `.env`, then:

```
.venv\Scripts\python prepare_data.py
.venv\Scripts\python -m streamlit run app.py
.venv\Scripts\python evaluate.py
```

On macOS or Linux use `.venv/bin/python` and `cp`.

## Workflow

```
inputs > orchestrator > image / clinical / lab agents (parallel) > research > verification > report
                          ^                                                     |
                          +---- conflict: second image reading + targeted search
```

If the conflict stays, an input is missing, or no relevant article is verified, the report abstains.

## Where each requirement is

| Requirement | File |
|---|---|
| Orchestrator, planning, routing | `medical/orchestrator.py`, `medical/graph.py` |
| Six specialized agents | `medical/*_agent.py` |
| Modalities: image, text, laboratory values, PDF | `app.py`, `medical/tools.py` |
| Four callable tools: `read_pdf_report`, `search_knowledge`, `check_lab_values`, `search_pubmed` | `medical/tools.py` |
| Shared state | `medical/state.py` |
| Conditional routing, verification feedback loop, abstention | `medical/verification_agent.py`, `medical/graph.py` |
| Retry, fallback, cached calls | `medical/llm.py`, `run_tool` in `medical/tools.py` |
| Interactive UI | `app.py` |
| F1, lab flag accuracy, citation correctness, abstention, latency, tokens, tool success | `evaluate.py` |
| Single-agent baseline | `medical/baseline.py` |

If every online model fails, simple Python rules keep the workflow running and the system abstains.

## Data

- X-rays: 20 test images (10 normal, 10 pneumonia) from PneumoniaMNIST, part of [MedMNIST](https://medmnist.com/), CC BY 4.0.
- Patients: `data/cases.json` and `data/synthetic_report.pdf` are synthetic. Each scenario pairs a public X-ray with an
  invented patient; they are not real matches.
- Evidence: PubMed E-utilities. Background notes: MedlinePlus, linked in `data/knowledge.json`.

No model is trained in this project: Gemini Flash classifies the images, and the F1 score measures it on the labels.

## Team

| Zakaria | Salma |
|---|---|
| `llm.py`, `state.py`, `graph.py` | `prepare_data.py`, `data/` |
| `orchestrator.py` | `tools.py` |
| `verification_agent.py` | `image_agent.py`, `clinical_agent.py`, `lab_agent.py` |
| `report_agent.py` | `research_agent.py` |
| `baseline.py`, `evaluate.py` | `app.py` |
