"""loaders.py -- load + validate the three sources."""
import pandas as pd
from config import PKB_CSV, MI_CSV, CRM_CSV


def load_pkb() -> pd.DataFrame:
    """Load parsed_pkb.csv. TODO: validate required metric columns exist;
    coerce turnaround_time_days to int; warn on synthetic-placeholder metrics."""
    return pd.read_csv(PKB_CSV)


def load_market_intelligence() -> pd.DataFrame:
    """Load market_intelligence.csv. TODO: validate provider_id uniqueness,
    non-negative volumes, cancer_focus in the controlled vocab."""
    return pd.read_csv(MI_CSV)


def load_crm() -> pd.DataFrame:
    """Load crm_notes.csv (may be empty for some providers). TODO: validate
    objection_category in the controlled vocab; keep most-recent note per
    (provider, category) by last_contact_date."""
    return pd.read_csv(CRM_CSV)
