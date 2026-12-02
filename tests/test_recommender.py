"""Unit and integration tests for the Least Squares Food Recommendation system."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src_code.data_loader import DEFAULT_DATASET_DIR, PROJECT_ROOT, load_dataset
from src_code.evaluate import evaluate_predictions, make_per_user_kfold_masks
from src_code.features import (
    CONTEXT_FEATURE_NAMES,
    build_pairwise_context,
    compute_haversine_matrix,
)
from src_code.least_squares_model import fit_recommender, main as cli_main, recommend_for_user
from src_code.models import (
    BiasLeastSquaresRecommender,
    HybridLeastSquaresRecommender,
    LegacyZeroFilledLeastSquares,
    MaskedALSRecommender,
)


@pytest.fixture(scope="module")
def loaded_data():
    ds = load_dataset(DEFAULT_DATASET_DIR, rating_target="food_rating")
    ctx, dist = build_pairwise_context(ds)
    return ds, ctx, dist


def test_dataset_preserves_explicit_zero_vs_unrated(loaded_data) -> None:
    ds, _, _ = loaded_data
    assert ds.rating_matrix.shape == (138, 130)
    assert int(ds.observed_mask.sum()) == 1161
    explicit_zeros = int(((ds.rating_matrix == 0.0) & ds.observed_mask).sum())
    assert explicit_zeros == 266
    assert int(np.isnan(ds.rating_matrix).sum()) == (138 * 130 - 1161)


def test_load_dataset_rejects_invalid_target() -> None:
    with pytest.raises(ValueError, match="rating_target"):
        load_dataset(DEFAULT_DATASET_DIR, rating_target="invalid_col")


def test_context_features_and_haversine(loaded_data) -> None:
    ds, ctx, dist = loaded_data
    assert ctx.shape == (138, 130, len(CONTEXT_FEATURE_NAMES))
    assert not np.isnan(ctx).any()
    assert not np.isnan(dist).any()

    # Exact zero distance for identical coordinates.
    self_dist = compute_haversine_matrix(
        np.array([22.14]), np.array([-100.98]), np.array([22.14]), np.array([-100.98])
    )
    assert self_dist[0, 0] == pytest.approx(0.0, abs=1e-9)

    # Ensure payment normalization matched lowercase visa/cash.
    assert ds.user_payments["U1001"]
    assert ds.place_payments[135106]


def test_masked_als_treats_explicit_zero_distinct_from_nan() -> None:
    # Synthetic 4x4 matrix where item 0 is rated 0 by users 0,1,2 and item 1 is rated 2.
    mat = np.array(
        [
            [0.0, 2.0, np.nan, 1.0],
            [0.0, 2.0, 1.0, np.nan],
            [0.0, 2.0, 2.0, 1.0],
            [np.nan, 2.0, 2.0, 1.0],
        ]
    )
    mask = ~np.isnan(mat)
    model = MaskedALSRecommender(n_factors=2, reg_bias=0.5, reg_factors=0.5, n_iters=20).fit(
        mat, mask
    )
    preds = model.predict_matrix()
    # Item 0 received explicit 0s, so its predicted rating for user 3 should stay well below item 1.
    assert preds[3, 0] < preds[3, 1] - 0.5
    assert model.train_rmse_history_[-1] <= model.train_rmse_history_[0]


def test_all_models_produce_finite_predictions(loaded_data) -> None:
    ds, ctx, _ = loaded_data
    legacy = LegacyZeroFilledLeastSquares().fit(ds.rating_matrix, ds.observed_mask)
    bias = BiasLeastSquaresRecommender().fit(ds.rating_matrix, ds.observed_mask)
    als = MaskedALSRecommender().fit(ds.rating_matrix, ds.observed_mask)
    hybrid = HybridLeastSquaresRecommender().fit(ds.rating_matrix, ds.observed_mask, ctx)

    for m in (
        legacy.predict_matrix(),
        bias.predict_matrix(),
        als.predict_matrix(),
        hybrid.predict_matrix(),
        hybrid.predict_ranking_matrix(),
    ):
        assert m.shape == (138, 130)
        assert np.isfinite(m).all()

    clipped = hybrid.predict_matrix(clip_bounds=(0.0, 2.0))
    assert clipped.min() >= 0.0
    assert clipped.max() <= 2.0


def test_recommendations_exclude_already_rated_including_zeros(loaded_data) -> None:
    ds, ctx, dist = loaded_data
    ranking_scores, rating_preds = fit_recommender(ds, ctx, model_name="hybrid")

    # U1068 explicitly rated places 132740 and 132732 as 0 food_rating.
    u_idx = ds.user_ids.index("U1068")
    rated_places = {ds.place_ids[i] for i in np.where(ds.observed_mask[u_idx])[0]}
    assert 132740 in rated_places

    recs = recommend_for_user(
        ds, ctx, dist, ranking_scores, rating_preds, user_id="U1068", top_n=10, max_distance_km=50.0
    )
    assert len(recs) == 10
    assert set(recs["Place_ID"]).isdisjoint(rated_places)
    assert (recs["Distance_KM"] <= 50.0).all()


def test_recommend_invalid_user_raises(loaded_data) -> None:
    ds, ctx, dist = loaded_data
    ranking_scores, rating_preds = fit_recommender(ds, ctx, model_name="bias")
    with pytest.raises(ValueError, match="Unknown userID"):
        recommend_for_user(ds, ctx, dist, ranking_scores, rating_preds, user_id="U9999")


def test_kfold_splits_cover_all_observations(loaded_data) -> None:
    ds, _, _ = loaded_data
    splits = make_per_user_kfold_masks(ds.observed_mask, n_folds=5, random_state=42)
    assert len(splits) == 5

    total_test = np.zeros_like(ds.observed_mask, dtype=int)
    for train_mask, test_mask in splits:
        assert not np.any(train_mask & test_mask)
        assert np.array_equal(train_mask | test_mask, ds.observed_mask)
        # Every user (min 3 ratings) retains >= 2 ratings in every fold's training set.
        assert (train_mask.sum(axis=1) >= 2).all()
        total_test += test_mask.astype(int)

    assert np.array_equal(total_test == 1, ds.observed_mask)

    # Sanity check metrics range on one fold using Bias model.
    tr, te = splits[0]
    train_mat = np.where(tr, ds.rating_matrix, np.nan)
    bias_preds = np.clip(BiasLeastSquaresRecommender().fit(train_mat, tr).predict_matrix(), 0.0, 2.0)
    metrics = evaluate_predictions(bias_preds, ds.rating_matrix, tr, te, k=5)
    assert 0.0 <= metrics["RMSE"] <= 2.0
    assert 0.0 <= metrics["HitRate@5"] <= 1.0
    assert 0.0 <= metrics["NDCG@5"] <= 1.0


def test_cli_runs_from_both_root_and_src_dir(tmp_path: Path) -> None:
    out_all = tmp_path / "all_recs.csv"
    cli_main(["--all-users", "--top-n", "3", "--output", str(out_all)])
    df_all = pd.read_csv(out_all)
    assert len(df_all) == 138 * 3
    assert set(["Ranking", "User_ID", "Place_ID", "Restaurant_Name", "Prediksi_Rating"]).issubset(
        df_all.columns
    )

    # Running script directly as subprocess from inside src_code/ must also succeed.
    out_sub = tmp_path / "sub_recs.csv"
    proc = subprocess.run(
        [sys.executable, "least_squares_model.py", "--user-id", "U1001", "--output", str(out_sub)],
        cwd=PROJECT_ROOT / "src_code",
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_sub.exists()
    df_sub = pd.read_csv(out_sub)
    assert len(df_sub) == 5
