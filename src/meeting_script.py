"""
meeting_script.py -- Output 3: tailored 30-second pitches.

"""

import json
import pandas as pd
from config import TOP_N
from src import prompts, grounding
from src.llm_client import generate

MAX_TESTS_IN_PITCH = 3


def _relevant_block(matched_ids: list, pkb: pd.DataFrame):
    sub = pkb[pkb["test_id"].isin(matched_ids)].head(MAX_TESTS_IN_PITCH)
    lines = [f"{r.test_id} | {r.Test} | {r.headline_metric}" for r in sub.itertuples()]
    return "\n".join(lines) if lines else "(no specifically matched tests)"


def write_scripts(oh_augmented: pd.DataFrame, mi: pd.DataFrame, pkb: pd.DataFrame) -> pd.DataFrame:
    rows = []
    top = oh_augmented.head(TOP_N)
    for _, row in top.iterrows():
        matched = [t for t in str(row["matched_test_ids"]).split("; ") if t]
        block = _relevant_block(matched, pkb)
        pub_topics = mi.loc[mi["provider_id"] == row["provider_id"],
                            "recent_pub_topics"].fillna("").iloc[0]

        # step-1 LLM role: a short fit rationale that feeds the pitch
        r_sys, r_usr = prompts.build_rationale_prompt(
            provider_name=row["provider_name"], specialty=row["specialty"],
            cancer_focus=row["cancer_focus"], pub_topics=pub_topics or "(none)",
            matched_tests_block=block)
        rationale = generate(r_sys, r_usr, expect_json=False).strip()

        m_sys, m_usr = prompts.build_meeting_prompt(
            provider_name=row["provider_name"], specialty=row["specialty"],
            cancer_focus=row["cancer_focus"], pub_topics=pub_topics or "(none)",
            market_trigger=row["market_trigger"], relevant_tests_block=block,
            rationale=rationale)
        try:
            ms = json.loads(generate(m_sys, m_usr, expect_json=True))
        except json.JSONDecodeError:
            rows.append(dict(provider_id=row["provider_id"], provider_name=row["provider_name"],
                             pitch="", why_now_used="", tests_referenced="",
                             ms_status="invalid_json_flagged"))
            continue

        check = grounding.validate_artifact(ms, pkb, kind="meeting")
        rows.append(dict(
            provider_id=row["provider_id"], provider_name=row["provider_name"],
            rank=row["rank"], cancer_focus=row["cancer_focus"],
            pitch=ms.get("pitch", ""), why_now_used=ms.get("why_now_used", ""),
            tests_referenced="; ".join(ms.get("tests_referenced", []) or []),
            ms_status="ok" if check["passed"] else "flagged:" + ",".join(check["flags"]),
        ))
    return pd.DataFrame(rows)
