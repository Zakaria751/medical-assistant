"""The four callable tools used by the agents."""
import io
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests
from langchain_core.tools import tool
from pypdf import PdfReader

KNOWLEDGE = json.loads(Path("data/knowledge.json").read_text(encoding="utf-8"))
PUBMED = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
# Example row: "WBC 18.4 10^9/L 5.0 - 15.0"
LAB_ROW = re.compile(r"^(.+?)\s+(\d+(?:\.\d+)?)\s+(\S+)\s+(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)$")


@tool
def read_pdf_report(pdf: bytes) -> dict:
    """Read a PDF report and return its text and its laboratory rows."""
    lines = []
    for page in PdfReader(io.BytesIO(pdf)).pages:
        lines += [line.strip() for line in (page.extract_text() or "").splitlines() if line.strip()]
    labs, text = [], []
    for line in lines:
        row = LAB_ROW.match(line)
        if row:
            test, value, unit, low, high = row.groups()
            labs.append({"test": test, "value": float(value), "unit": unit,
                         "low": float(low), "high": float(high)})
        else:
            text.append(line)
    return {"text": "\n".join(text), "labs": labs}


@tool
def search_knowledge(query: str) -> list[dict]:
    """Search the local MedlinePlus notes about childhood chest conditions and laboratory tests."""
    words = set(re.findall(r"[a-z]{3,}", query.lower()))
    scored = [(len(words & set(re.findall(r"[a-z]{3,}", (note["title"] + " " + note["text"]).lower()))), note)
              for note in KNOWLEDGE]
    ranked = sorted(scored, key=lambda pair: pair[0], reverse=True)
    return [note for score, note in ranked[:2] if score > 0]


@tool
def check_lab_values(labs: list[dict]) -> list[dict]:
    """Flag each laboratory value as LOW, NORMAL or HIGH against its supplied reference range."""
    table = pd.DataFrame(labs, columns=["test", "value", "unit", "low", "high"])
    for column in ("value", "low", "high"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    table = table.dropna(subset=["test", "value"])
    table["flag"] = "NORMAL"
    table.loc[table["value"] < table["low"], "flag"] = "LOW"
    table.loc[table["value"] > table["high"], "flag"] = "HIGH"
    table.loc[table["low"].isna() | table["high"].isna(), "flag"] = "NO RANGE"
    return table.astype(object).where(table.notna(), None).to_dict("records")


def pubmed_request(endpoint: str, **params) -> requests.Response:
    response = requests.get(PUBMED + endpoint, params={"db": "pubmed", **params}, timeout=20)
    response.raise_for_status()
    return response


@tool
def search_pubmed(query: str) -> list[dict]:
    """Search PubMed and return up to 4 articles with PMID, title, year, link and abstract."""
    found = pubmed_request("esearch.fcgi", term=query, retmax=4, retmode="json", sort="relevance").json()
    pmids = found["esearchresult"].get("idlist", [])
    if not pmids:
        return []
    time.sleep(0.4)  # PubMed allows 3 requests per second
    root = ET.fromstring(pubmed_request("efetch.fcgi", id=",".join(pmids), retmode="xml").content)
    articles = []
    for item in root.iter("PubmedArticle"):
        pmid = item.findtext("MedlineCitation/PMID")
        title = item.find(".//ArticleTitle")
        abstract = " ".join("".join(part.itertext()) for part in item.findall(".//Abstract/AbstractText"))
        articles.append({
            "pmid": pmid,
            "title": "".join(title.itertext()) if title is not None else "",
            "year": item.findtext(".//JournalIssue/PubDate/Year") or "",
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            "abstract": abstract[:600],
        })
    return articles


def run_tool(agent, selected_tool, args, calls, attempts=3):
    """Run a tool with retry and record every attempt. Returns None if all attempts fail."""
    for attempt in range(attempts):
        start = time.perf_counter()
        result, error_text = None, ""
        try:
            result = selected_tool.invoke(args)
        except Exception as error:
            error_text = str(error)[:200] or type(error).__name__
        calls.append({"agent": agent, "type": "tool", "name": selected_tool.name, "ok": not error_text,
                      "seconds": round(time.perf_counter() - start, 2), "tokens": 0, "error": error_text})
        if not error_text:
            return result
        if attempt < attempts - 1:
            time.sleep(attempt + 1)
    return None
