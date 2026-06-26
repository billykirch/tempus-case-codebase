"""
pipeline.py -- run-once orchestration.

   load 3 sources
     -> rank_providers ................ Output 1: Ranked List (deterministic)
     -> handle_objections (top N) ..... Output 2: OH-Augmented Ranked List
     -> write_scripts (top N) ......... Output 3: Meeting Scripts
     -> write CSVs to outputs/

"""

from config import OUT, TOP_N
from src import loaders, ranking
from src.objection_handler import handle_objections
from src.meeting_script import write_scripts


def main():
    pkb = loaders.load_pkb()
    mi = loaders.load_market_intelligence()
    crm = loaders.load_crm()

    ranked = ranking.rank_providers(mi, pkb)                 # Output 1
    ranked.to_csv(OUT / "ranked_list.csv", index=False)

    oh = handle_objections(ranked, crm, pkb)                 # Output 2
    oh.to_csv(OUT / "oh_augmented_ranked_list.csv", index=False)

    scripts = write_scripts(oh, mi, pkb)                     # Output 3
    scripts.to_csv(OUT / "meeting_scripts.csv", index=False)

    print(f"Done. Top {TOP_N} enriched. outputs/ written.")


if __name__ == "__main__":
    main()
