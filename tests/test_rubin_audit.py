"""Small in-memory checks, no research datasets needed."""
import numpy as np
import pytest

from experimental.rubin_audit.benchmark import (
    K, NAMES, apply_calibration, calibrate, check_scores, fit_candidates, paired, strict_subset, summarize,
)


def test_broad_scores_use_marginals_and_unsupported_classes_stay_visible():
    p = np.zeros((2, K))
    p[0, [NAMES.index(k) for k in ("TDE", "ILOT", "KN")]] = [.31, .31, .38]
    p[1, NAMES.index("RRL")] = 1.
    y = np.array([NAMES.index("TDE"), NAMES.index("RRL")])
    m = summarize(p, y)
    assert m["broad_marginal_correct"] == 2
    assert m["correct"] == 1 and m["high_score_n"] == 1
    assert m["classes"]["KN"]["precision"] == 0 and m["classes"]["KN"]["recall"] is None
    assert m["classes"]["RRL"]["recall"] == 1
    assert m["confusions"] == [["TDE", "KN", 1]]
    assert paired(p, p, y)["accuracy_change_95"] == [0., 0.]


def test_calibrator_leaves_order_intact_and_forbids_incomplete_or_test_splits():
    p = np.tile(np.array([.96, .04] + [0.] * (K - 2)), (30, 1))
    y = np.arange(len(p)) % 2
    q = apply_calibration(p, calibrate(p, y))
    assert np.all(q[:, 0] < p[:, 0])
    np.testing.assert_array_equal(p.argmax(1), q.argmax(1))
    with pytest.raises(ValueError, match="exactly"):
        fit_candidates(np.zeros((30, 2)), y, p,
                       np.array(["train", "val_select", "val_cal", "test", "train"] * 6))
    with pytest.raises(ValueError, match="Invalid"):
        check_scores(p * np.nan)


def test_strict_subset_preserves_identity_and_split(tmp_path):
    path = tmp_path / "manifest.npz"
    ids = ["171387531490755301", "171387531490755302"]
    np.savez(path, oids=ids, labels=[1, 3], splits=["train", "test"], label_src=["x", "y"])
    assert strict_subset(path, ids, ["train", "test"], [1, 2]).tolist() == [True, False]
    with pytest.raises(ValueError, match="changed split"):
        strict_subset(path, ids, ["train", "train"], [1, 3])


def test_domain_contamination_counts_selected_objects_not_reference_objects():
    p = np.zeros((3, K))
    p[0, [NAMES.index(k) for k in ("RRL", "AGN", "SNII")]] = [.4, .35, .25]
    p[1:, NAMES.index("EB")] = 1.
    y = np.array([NAMES.index(k) for k in ("SNII", "EB", "RRL")])
    result = summarize(p, y)["domains"]
    assert result["galactic_reference"] == 2 and result["split"] == 1
    assert result["leading"]["galactic_list"] == 3
    assert result["leading"]["galactic_contamination"] == 1 / 3
    assert result["leading"]["extragalactic_contamination"] is None
    assert result["summed"]["extragalactic_contamination"] == 0
