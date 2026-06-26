"""
llm_client.py -- one generate() interface, swappable backends.

"""
from __future__ import annotations
import json, os, time, random, re, collections
import google.generativeai as genai 
from config import LLM_BACKEND, GEMINI_MODEL, GEMINI_RPM, MAX_RETRIES


def generate(system: str, user: str, *, expect_json: bool = False) -> str:
    """Single entry point. Returns raw model text (JSON string if expect_json)."""
    if LLM_BACKEND == "mock":
        return _mock_generate(system, user, expect_json)
    if LLM_BACKEND == "gemini":
        return _gemini_generate(system, user, expect_json)
    raise ValueError(f"unknown LLM_BACKEND: {LLM_BACKEND}")


# --- MOCK (offline, no key) ---------------

def _mock_generate(system: str, user: str, expect_json: bool) -> str:
    """
    Deterministic stand-in so pipeline LOGIC is validatable. It reads cues from
    the prompt and returns plausibly-shaped output. It intentionally cites a
    real value pulled from the prompt context so grounding.py exercises the
    happy path; when no metric is present it returns needs_human_review=true so
    the failure path is exercised too.
    """
    if not expect_json:
        return "Mock rationale: these panels align with the provider's stated cancer focus."

    # crude context probe: grab the first 'headline_metric'-looking token block
    metric = _first_metric(user)
    if "needs_human_review" in user and metric is None:
        return json.dumps({"rebuttal": "", "cited_test_id": "", "cited_value": "",
                           "needs_human_review": True})
    if '"rebuttal"' in user:
        return json.dumps({
            "rebuttal": f"Understood. Tempus addresses this directly: {metric}.",
            "cited_test_id": _first_test_id(user) or "",
            "cited_value": metric or "",
            "needs_human_review": metric is None,
        })
    # meeting script shape
    return json.dumps({
        "pitch": "Given your focus, Tempus profiling fits your patients; "
                 "worth a look given the recent approval.",
        "why_now_used": "recent approval",
        "tests_referenced": [_first_test_id(user) or "T001"],
    })


def _first_metric(text: str):
    # mock helper: pull a value after a '|' in a candidate/relevant tests block
    m = re.search(r"\|\s*([^|\n]{8,80}?)\s*\|\s*\d", text)
    return m.group(1).strip() if m else None

def _first_test_id(text: str):
    m = re.search(r"\b(T\d{3})\b", text)
    return m.group(1) if m else None


# --- GEMINI  --------------------------------

class _RateLimiter:
    """Keeps calls under `rpm` requests per rolling 60-second window."""
    def __init__(self, rpm: int):
        self.rpm = rpm
        self.calls = collections.deque()   # timestamps of recent calls

    def wait(self):
        now = time.monotonic()
        # drop timestamps older than the 60s window
        while self.calls and now - self.calls[0] > 60:
            self.calls.popleft()
        if len(self.calls) >= self.rpm:
            sleep_for = 60 - (now - self.calls[0]) + 0.05   # small safety margin
            if sleep_for > 0:
                time.sleep(sleep_for)
            now = time.monotonic()
            while self.calls and now - self.calls[0] > 60:
                self.calls.popleft()
        self.calls.append(time.monotonic())

_pacer = _RateLimiter(GEMINI_RPM)


def _gemini_generate(system: str, user: str, expect_json: bool) -> str:
    """
    Call google-generativeai with system+user, JSON mode when
    expect_json. _pacer.wait() runs before every attempt so the client paces
    itself under GEMINI_RPM instead of firing as fast as Python loops --
    that's the change that actually stops "Exhausted retries": the old code
    only reacted to 429s after the fact, with a retry budget too small to
    outlast a real RPM window.
    """
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    for attempt in range(MAX_RETRIES):
        _pacer.wait()                       # <-- proactive: blocks pre-emptively
        try:
            model = genai.GenerativeModel(GEMINI_MODEL, system_instruction=system)
            cfg = {"response_mime_type": "application/json"} if expect_json else {}
            return model.generate_content(user, generation_config=cfg).text
        except NotImplementedError:
            raise
        except Exception as e:          
            if _is_daily_quota(e):      # RPD -> backoff won't help
                raise RuntimeError("Gemini daily quota (RPD) exhausted; resets midnight PT") from e
            # exp backoff + jitter, generous ceiling so a real RPM window can
            # fully clear (60s) rather than giving up mid-window
            sleep = min(2 ** attempt + random.random(), 65)
            print(f"  [gemini] 429 on attempt {attempt+1}/{MAX_RETRIES}, "
                  f"sleeping {sleep:.1f}s")
            time.sleep(sleep)
    raise RuntimeError(
        f"exhausted {MAX_RETRIES} retries -- check GEMINI_RPM in config.py "
        f"matches the live limit shown in AI Studio for this model/project")

def _is_daily_quota(exc) -> bool:
    return "RPD" in str(exc) or "daily" in str(exc).lower()