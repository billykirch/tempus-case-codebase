"""Central config -- the dials you tune without touching logic."""
from pathlib import Path

# --- model backend ----------------------------------------------------------
LLM_BACKEND = "gemini"          # "mock" (offline, no key) | "gemini" (free tier)
GEMINI_MODEL = "gemini-3.1-flash-lite"
GEMINI_RPM = 15
MAX_RETRIES = 8               # exponential backoff attempts on recoverable 429s

# --- pipeline scope ---------------------------------------------------------
TOP_N = 10                    # generate OH + meeting scripts for top N only
RANKED_LIST_LEN = 50          # length of the ranked list output (Output 1)

# --- ranking rubric weights (deterministic, auditable) ----------------------
# sum to 1.0;
WEIGHTS = {
    "volume":        0.40,    # est_genomic_eligible_volume, normalized
    "specialty_fit": 0.30,    # cancer_focus -> matching PKB tests
    "publications":  0.15,    # pub relevance to oncology panels
    "why_now":       0.10,    # market_trigger present/strength
    "crm_warmth":    0.05,    # existing relationship / history
}

# --- paths ------------------------------------------------------------------
ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
PKB_CSV = DATA / "parsed_pkb.csv"
MI_CSV = DATA / "market_intelligence.csv"
CRM_CSV = DATA / "crm_notes.csv"
