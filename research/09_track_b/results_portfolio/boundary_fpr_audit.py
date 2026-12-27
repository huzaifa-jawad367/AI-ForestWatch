"""Measure boundary and interior recall under common false-positive budgets."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qualitative_audit import ARCH, DIRS, counts, load, strata


def cutoff(scores, negative):
    """Exclude the first score group that would exceed the 5% false-positive cap."""
    negatives = scores[negative]
    allowed = len(negatives) // 20
    index = len(negatives) - allowed - 1
    limit = np.partition(negatives, index)[index]
    return float(np.nextafter(np.float64(limit), np.inf))


def main():
    roster = pd.concat([pd.read_csv(folder / "comparison.csv").assign(folder=str(folder))
                        for folder in DIRS])
    assert len(roster) == 45 and roster.run.is_unique
    rows = []
    for district, runs in roster.groupby("district"):
        target, _, ids = load(next(runs.itertuples()))
        masks = strata(target)
        for run in runs.itertuples():
            labels, scores32, run_ids = load(run)
            np.testing.assert_array_equal(ids, run_ids)
            np.testing.assert_array_equal(target, labels)
            scores = scores32.astype(np.float64)
            district_cutoff = cutoff(scores, labels == 0)
            district_pred = scores >= district_cutoff
            district_fpr = district_pred[labels == 0].mean()
            assert district_fpr <= .05
            np.testing.assert_allclose(district_pred[labels == 1].mean(),
                                       run.stitched_recall_ceiling_5pct, atol=1e-9)
            for stratum in ("boundary", "interior"):
                area = masks[stratum]
                local_cutoff = cutoff(scores, area & (labels == 0))
                for policy, threshold in (("district_cap", district_cutoff),
                                          ("stratum_cap", local_cutoff)):
                    confusion = {key: int(value.sum()) for key, value in
                                 counts(labels, scores >= threshold, area).items()}
                    recall = confusion["tp"] / (confusion["tp"] + confusion["fn"])
                    fpr = confusion["fp"] / (confusion["fp"] + confusion["tn"])
                    if policy == "stratum_cap":
                        assert fpr <= .05
                    rows.append(dict(district=district, architecture=run.architecture,
                                     run=run.run, seed=run.seed, stratum=stratum,
                                     policy=policy, threshold=threshold,
                                     district_fpr=district_fpr, recall=recall, fpr=fpr,
                                     **confusion))
    result = pd.DataFrame(rows)
    result.to_csv(Path(__file__).with_name("boundary_fpr_audit.csv"), index=False)
    summary = result.groupby(["policy", "district", "architecture", "stratum"])[
        ["recall", "fpr"]].mean().reset_index()
    summary.to_csv(Path(__file__).with_name("boundary_fpr_summary.csv"), index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
