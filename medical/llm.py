"""Online model access: Groq and Gemini through LangChain, with cache, retry and fallback."""
import hashlib
import json
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

load_dotenv()

# Models are tried in order. If one fails, the next one is the fallback.
TEXT_MODELS = [
    ("groq", "openai/gpt-oss-120b"),
    ("groq", "openai/gpt-oss-20b"),
    ("gemini", "gemini-3.5-flash-lite"),
]
VISION_MODELS = [
    ("gemini", "gemini-3.5-flash-lite"),
    ("gemini", "gemini-3.8-flash"),
]
ATTEMPTS = 2
MAX_WAIT = 60  # seconds; for a longer rate limit we move to the next model
CACHE_DIR = Path(".cache")
use_cache = True  # evaluate.py turns this off to measure real latency and tokens


class ModelUnavailable(Exception):
    """Every model in the list failed."""


def build_model(provider: str, name: str):
    if provider == "groq":
        return ChatGroq(model=name, max_retries=0, temperature=0, max_tokens=1500,
                        reasoning_effort="low", timeout=60)
    return ChatGoogleGenerativeAI(model=name, max_retries=1, timeout=60)


def wait_time(error: Exception, attempt: int) -> float:
    """Seconds to wait before a retry. Uses the time the API asks for when it gives one."""
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    if headers.get("retry-after"):
        return float(headers["retry-after"])
    match = re.search(r"retry in ([\d.]+)s", str(error))
    return float(match.group(1)) + 1 if match else 2.0 * (attempt + 1)


def is_retryable(error: Exception) -> bool:
    """Bad keys and bad requests fail the same way every time, so they are not retried."""
    code = getattr(error, "status_code", None) or getattr(error, "code", None)
    if code is None:
        match = re.search(r"\b(4\d\d|5\d\d)\b", str(error))
        code = int(match.group(1)) if match else None
    return code not in (400, 401, 403, 404)


def call_llm(agent, system, content, calls, schema=None, tools=None, models=TEXT_MODELS):
    """Call a model and record the call.

    With `schema` it returns a validated Pydantic object.
    With `tools` it returns the tool calls that the model decided to make.
    """
    key = json.dumps([models, system, content, schema and schema.model_json_schema(),
                      tools and [tool.name for tool in tools]], default=str)
    cache_file = CACHE_DIR / f"{hashlib.sha256(key.encode()).hexdigest()}.json"
    if use_cache and cache_file.exists():
        saved = json.loads(cache_file.read_text(encoding="utf-8"))
        calls.append({"agent": agent, "type": "llm", "name": "cache", "ok": True,
                      "seconds": 0.0, "tokens": 0, "error": ""})
        return schema.model_validate(saved) if schema else saved

    messages = [SystemMessage(system), HumanMessage(content)]
    for provider, name in models:
        for attempt in range(ATTEMPTS):
            start = time.perf_counter()
            try:
                model = build_model(provider, name)
                if schema:
                    options = {"strict": True} if provider == "groq" else {}
                    output = model.with_structured_output(
                        schema, method="json_schema", include_raw=True, **options).invoke(messages)
                    message, result = output["raw"], output["parsed"]
                    if result is None:
                        raise ValueError("the model did not return valid JSON")
                else:
                    message = model.bind_tools(tools, tool_choice="any").invoke(messages)
                    result = message.tool_calls
                    if not result:
                        raise ValueError("the model did not call a tool")
            except Exception as error:
                calls.append({"agent": agent, "type": "llm", "name": name, "ok": False,
                              "seconds": round(time.perf_counter() - start, 2), "tokens": 0,
                              "error": str(error)[:200]})
                wait = wait_time(error, attempt)
                if not is_retryable(error) or wait > MAX_WAIT:
                    break
                if attempt < ATTEMPTS - 1:
                    time.sleep(wait)
                continue
            calls.append({"agent": agent, "type": "llm", "name": name, "ok": True,
                          "seconds": round(time.perf_counter() - start, 2),
                          "tokens": (message.usage_metadata or {}).get("total_tokens", 0), "error": ""})
            if use_cache:
                CACHE_DIR.mkdir(exist_ok=True)
                saved = result.model_dump() if schema else result
                cache_file.write_text(json.dumps(saved), encoding="utf-8")
            return result
    raise ModelUnavailable(f"No online model answered for {agent}.")
