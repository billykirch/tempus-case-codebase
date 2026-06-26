"""objection_handler.py -- Output 2: OH-Augmented Ranked List.

Flow per top-N provider:
  1. (deterministic) pull most-recent objection from CRM, if any.
       no CRM history -> blank OH.
  2. (deterministic) select PKB rows whose objection_categories match the
       category, prioritizing the provider's own matched tests.
       no matching test (e.g. cost_reimbursement) -> skip generation, flag.
  3. (LLM) build_objection_prompt -> generate(expect_json=True).
  4. (deterministic) verify the cited metric against the PKB -> attach status.
"""
import json
import pandas as pd
from config import TOP_N
from src import prompts, grounding
from src.llm_client import generate


def _latest_crm(crm: pd.DataFrame, provider_id) -> pd.Series | None:
    notes = crm[crm["provider_id"] == provider_id]
    if notes.empty:
        return None
    return notes.sort_values("last_contact_date").iloc[-1]


def _candidate_block(category: str, matched_ids: list, pkb: pd.DataFrame):
    """PKB rows addressing this objection category; provider's own matched
    tests first. Returns (block_text, candidate_df)."""
    cat = pkb[pkb["objection_categories"].fillna("").str.contains(category, case=False)]
    if cat.empty:
        return "(no test in the knowledge base carries a metric for this objection)", cat
    cat = cat.copy()
    cat["_priority"] = cat["test_id"].apply(lambda t: 0 if t in matched_ids else 1)
    cat = cat.sort_values(["_priority", "turnaround_time_days"])
    lines = [f'{r.test_id} | {r.Test} | {r.headline_metric} | '
             f'{r.turnaround_time_days} | {r.regulatory_status}'
             for r in cat.itertuples()]
    return "\n".join(lines), cat


def handle_objections(ranked: pd.DataFrame, crm: pd.DataFrame, pkb: pd.DataFrame) -> pd.DataFrame:
    out = ranked.copy()
    cols = ["objection_category", "objection_note", "oh_rebuttal",
            "oh_cited_test_id", "oh_cited_value", "oh_status"]
    for c in cols:
        out[c] = ""

    top = out.head(TOP_N)
    for idx, row in top.iterrows():
        note = _latest_crm(crm, row["provider_id"])
        if note is None:
            out.at[idx, "oh_status"] = "no_crm_history"
            continue

        category = note["objection_category"]
        matched = [t for t in str(row["matched_test_ids"]).split("; ") if t]
        block, cand = _candidate_block(category, matched, pkb)
        out.at[idx, "objection_category"] = category
        out.at[idx, "objection_note"] = note["objection_note"]

        if cand.empty:                                   # nothing to ground in
            out.at[idx, "oh_status"] = "no_supporting_metric_flagged"
            continue

        system, user = prompts.build_objection_prompt(
            objection_category=category, objection_note=note["objection_note"],
            provider_name=row["provider_name"], cancer_focus=row["cancer_focus"],
            candidate_tests_block=block)
        try:
            obj = json.loads(generate(system, user, expect_json=True))
        except json.JSONDecodeError:
            out.at[idx, "oh_status"] = "invalid_json_flagged"
            continue

        check = grounding.validate_artifact(obj, pkb, kind="objection")
        out.at[idx, "oh_rebuttal"]     = obj.get("rebuttal", "")
        out.at[idx, "oh_cited_test_id"] = obj.get("cited_test_id", "")
        out.at[idx, "oh_cited_value"]   = obj.get("cited_value", "")
        out.at[idx, "oh_status"] = "grounded" if check["passed"] else \
            "flagged:" + ",".join(check["flags"])
    return out
