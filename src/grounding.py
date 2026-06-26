"""
grounding.py -- the anti-hallucination check + validation layer.

"""

import re
import pandas as pd


def _row_haystack(r: pd.Series) -> str:
    return " ".join([
        str(r["headline_metric"]), f'{r["turnaround_time_days"]} days',
        str(r["regulatory_status"]), str(r["sample_type"]),
        str(r["Test"]), str(r["panel_gene_count"]),
    ]).lower()


def verify_citation(cited_test_id: str, cited_value: str, pkb: pd.DataFrame) -> bool:
    """True iff cited_value can be traced to the named PKB row's metric fields.
    Substring match first; numeric fallback so '9 days' verifies against TAT=9."""
    if not cited_test_id or not str(cited_value).strip():
        return False
    rows = pkb[pkb["test_id"] == cited_test_id]
    if rows.empty:
        return False
    hay = _row_haystack(rows.iloc[0])
    cv = " ".join(str(cited_value).lower().split())
    if cv and cv in hay:
        return True
    nums = re.findall(r"\d+", cv)
    return bool(nums) and all(n in hay for n in nums)


def validate_artifact(obj: dict, pkb: pd.DataFrame, kind: str) -> dict:
    """Run checks on one generated object. Returns {passed, flags}.
    Anything unverified is FLAGGED, never silently shipped."""
    flags = []

    if kind == "objection":
        for k in ("rebuttal", "cited_test_id", "cited_value", "needs_human_review"):
            if k not in obj:
                flags.append(f"missing_key:{k}")
        if obj.get("needs_human_review"):
            flags.append("needs_human_review")
        elif obj.get("cited_value"):
            if not verify_citation(obj.get("cited_test_id", ""),
                                   obj.get("cited_value", ""), pkb):
                flags.append("unverified_citation")
        elif obj.get("rebuttal"):
            flags.append("rebuttal_without_citation")

    elif kind == "meeting":
        for k in ("pitch", "why_now_used", "tests_referenced"):
            if k not in obj:
                flags.append(f"missing_key:{k}")
        valid_ids = set(pkb["test_id"])
        for tid in obj.get("tests_referenced", []) or []:
            if tid not in valid_ids:
                flags.append(f"unknown_test:{tid}")
        words = len(str(obj.get("pitch", "")).split())
        if words > 140:
            flags.append(f"pitch_too_long:{words}w")

    # 'needs_human_review' is an expected, valid outcome
    blocking = [f for f in flags if f != "needs_human_review"]
    return {"passed": not blocking, "flags": flags}
