"""
ranking.py -- DETERMINISTIC impact score + ranked list (Output 1).

"""

import pandas as pd
from config import WEIGHTS, RANKED_LIST_LEN

# cancer_focus (controlled vocab) -> keywords searched across a test's text.
# Broad pan-solid panels match many foci, which is clinically realistic.
FOCUS_KEYWORDS = {
    "colorectal":       ["colorectal", "crc", "gi ", "kras", "nras"],
    "ovarian":          ["ovarian", "gynecologic", "hrd", "brca", "parp", "loh"],
    "breast":           ["breast", "her2", "trop2", "adc", "nectin"],
    "NSCLC":            ["nsclc", "lung", "fusion", "egfr", "alk", "ret", "braf", "rearrangement"],
    "urothelial":       ["urothelial", "gu", "nectin-4", "bladder", "adc"],
    "pancreatic":       ["pancreatic", "pdac", "folfirinox", "basal"],
    "multiple_myeloma": ["myeloma", "heme", "hematologic", "bone marrow", "fish"],
    "CUP":              ["unknown primary", "cup", "tumor origin", "68 cancer", "primary among"],
    "general_solid":    ["solid", "pan-solid", "broad", "exome", "comprehensive"],
}
PAN_SOLID = {"solid tumor", "solid-tumor", "pan-solid", "advanced solid"}


def _test_text(row: pd.Series) -> str:
    return " ".join(str(row[c]) for c in
                    ["Best-Fit Oncology Subfield", "Specialists Most Likely to Order",
                     "headline_metric", "Patient Target", "Test"]).lower()


def relevant_tests(provider_focus: str, pkb: pd.DataFrame) -> list:
    """Return test_ids of oncology tests relevant to a provider's cancer focus."""
    onc = pkb[pkb["Oncological Use (T/F)"] == True].copy()
    kws = FOCUS_KEYWORDS.get(provider_focus, [])
    hits = []
    for _, r in onc.iterrows():
        text = _test_text(r)
        focus_hit = any(k in text for k in kws)
        pansolid_hit = (provider_focus != "multiple_myeloma") and any(p in text for p in PAN_SOLID)
        if focus_hit or pansolid_hit:
            hits.append(r["test_id"])
    return hits


def specialty_fit(provider_focus: str, pkb: pd.DataFrame):
    """Raw fit = how many Tempus tests serve this focus (+ the matched ids)."""
    ids = relevant_tests(provider_focus, pkb)
    return len(ids), ids


def _minmax(s: pd.Series) -> pd.Series:
    """Normalize to 0-1. If every value is identical, return neutral 1.0 when
    positive (signal uniformly present) else 0.0."""
    lo, hi = s.min(), s.max()
    if hi == lo:
        return pd.Series([1.0 if hi > 0 else 0.0] * len(s), index=s.index)
    return (s - lo) / (hi - lo)


def rank_providers(mi: pd.DataFrame, pkb: pd.DataFrame) -> pd.DataFrame:
    """Score every provider with the weighted rubric, return ranked DataFrame
    (descending) truncated to RANKED_LIST_LEN. Per-component columns kept
    visible for auditability. This is Output 1."""
    df = mi.copy()

    fits = df["cancer_focus"].apply(lambda f: specialty_fit(f, pkb))
    df["specialty_fit_raw"] = [n for n, _ in fits]
    df["matched_test_ids"] = ["; ".join(ids) for _, ids in fits]

    df["why_now_raw"] = df["market_trigger"].fillna("").str.strip().ne("").astype(int)

    df["volume_score"]       = _minmax(df["est_genomic_eligible_volume"].astype(float))
    df["specialty_fit"]      = _minmax(df["specialty_fit_raw"].astype(float))
    df["publications_score"] = _minmax(df["recent_pub_count"].astype(float))
    df["why_now_score"]      = df["why_now_raw"].astype(float)
    df["crm_warmth_score"]   = _minmax(df["historical_orders_12mo"].astype(float))

    df["impact_score"] = (
        WEIGHTS["volume"]        * df["volume_score"] +
        WEIGHTS["specialty_fit"] * df["specialty_fit"] +
        WEIGHTS["publications"]  * df["publications_score"] +
        WEIGHTS["why_now"]       * df["why_now_score"] +
        WEIGHTS["crm_warmth"]    * df["crm_warmth_score"]
    ).round(4)

    cols = ["provider_id", "provider_name", "organization", "specialty", "cancer_focus",
            "est_genomic_eligible_volume", "volume_score", "specialty_fit",
            "publications_score", "why_now_score", "crm_warmth_score", "impact_score",
            "matched_test_ids", "market_trigger"]
    ranked = (df[cols].sort_values("impact_score", ascending=False)
                      .head(RANKED_LIST_LEN).reset_index(drop=True))
    ranked.insert(0, "rank", ranked.index + 1)
    return ranked
