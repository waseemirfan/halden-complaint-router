"""Draw five complaints per desk using the course-provided learner-ID seed rule."""

import hashlib
import sys
from pathlib import Path

import pandas as pd


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit(
            "Usage: python scripts/make_eval40.py EVAL_POOL_CSV LEARNER_ID OUT_CSV"
        )
    pool_csv, learner_id, out_csv = sys.argv[1:4]
    seed = int(hashlib.sha256(learner_id.strip().lower().encode()).hexdigest()[:8], 16)
    pool = pd.read_csv(pool_csv)
    eval40 = pool.groupby("desk", group_keys=False).sample(n=5, random_state=seed)
    eval40 = eval40.sample(frac=1, random_state=seed).reset_index(drop=True)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    eval40.to_csv(out_csv, index=False)
    print(f"{len(eval40)} complaints written to {out_csv} for seed {seed}")


if __name__ == "__main__":
    main()

