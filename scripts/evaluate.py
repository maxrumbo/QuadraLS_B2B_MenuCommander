"""Offline 5-fold cross-validation and model comparison suite."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from quadrals.data_loader import DEFAULT_DATASET_DIR, RestaurantDataset, load_dataset
from quadrals.features import build_pairwise_context
from quadrals.models import (
    BiasLeastSquaresRecommender,
    HybridLeastSquaresRecommender,
    LegacyZeroFilledLeastSquares,
    MaskedALSRecommender,
)


def make_per_user_kfold_masks(
    observed_mask: np.ndarray, n_folds: int = 5, random_state: int = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Split each user's observed items round-robin across folds so every user stays in train."""
    rng = np.random.default_rng(random_state)
    n_users, n_places = observed_mask.shape
    fold_assignments = np.full((n_users, n_places), -1, dtype=int)

    for u in range(n_users):
        obs_items = np.where(observed_mask[u])[0]
        shuffled = rng.permutation(obs_items)
        for pos, item_idx in enumerate(shuffled):
            fold_assignments[u, item_idx] = pos % n_folds

    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for fold in range(n_folds):
        test_mask = fold_assignments == fold
        train_mask = observed_mask & ~test_mask
        splits.append((train_mask, test_mask))
    return splits


def _ndcg_at_k(relevances: np.ndarray, k: int) -> float:
    rel_k = relevances[:k]
    discounts = np.log2(np.arange(2, len(rel_k) + 2))
    dcg = float(np.sum(rel_k / discounts))

    ideal = np.sort(relevances)[::-1][:k]
    idcg = float(np.sum(ideal / np.log2(np.arange(2, len(ideal) + 2))))
    return dcg / idcg if idcg > 0.0 else 0.0


def evaluate_predictions(
    pred_score_matrix: np.ndarray,
    rating_matrix: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    k: int = 5,
    pred_rating_matrix: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute RMSE, MAE, Precision@K, Recall@K, NDCG@K, and HitRate@K on a fold."""
    rating_preds = pred_rating_matrix if pred_rating_matrix is not None else pred_score_matrix
    y_true = rating_matrix[test_mask]
    y_pred = rating_preds[test_mask]

    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))

    precisions: List[float] = []
    recalls: List[float] = []
    ndcgs: List[float] = []
    hits: List[float] = []

    n_users = rating_matrix.shape[0]
    for u in range(n_users):
        test_items = np.where(test_mask[u])[0]
        if len(test_items) == 0:
            continue

        # Relevant held-out items have rating >= 1 (scale is 0, 1, 2).
        test_ratings_u = rating_matrix[u, test_items]
        relevant_set = set(test_items[test_ratings_u >= 1.0].tolist())
        if not relevant_set:
            continue

        candidate_items = np.where(~train_mask[u])[0]
        candidate_scores = pred_score_matrix[u, candidate_items]
        ranked_order = candidate_items[np.argsort(candidate_scores)[::-1]]
        top_k = ranked_order[:k]

        n_hit = sum(1 for item in top_k if item in relevant_set)
        precisions.append(n_hit / float(k))
        recalls.append(n_hit / float(len(relevant_set)))
        hits.append(1.0 if n_hit > 0 else 0.0)

        rel_map = {int(item): float(rating_matrix[u, item]) for item in test_items}
        ranked_rels = np.array([rel_map.get(int(item), 0.0) for item in ranked_order], dtype=np.float64)
        ndcgs.append(_ndcg_at_k(ranked_rels, k=k))

    return {
        "RMSE": rmse,
        "MAE": mae,
        f"Precision@{k}": float(np.mean(precisions)) if precisions else 0.0,
        f"Recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"NDCG@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        f"HitRate@{k}": float(np.mean(hits)) if hits else 0.0,
    }


def cross_validate_models(
    dataset: RestaurantDataset,
    context_features: np.ndarray,
    n_folds: int = 5,
    k: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Run K-fold cross-validation across baseline and improved Least Squares models."""
    splits = make_per_user_kfold_masks(
        dataset.observed_mask, n_folds=n_folds, random_state=random_state
    )

    def _run_legacy(train_mat: np.ndarray, train_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        m = LegacyZeroFilledLeastSquares(reg=0.01).fit(train_mat, train_mask)
        preds = m.predict_matrix()
        return preds, np.clip(preds, 0.0, 2.0)

    def _run_bias(train_mat: np.ndarray, train_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        m = BiasLeastSquaresRecommender(reg_bias=5.0).fit(train_mat, train_mask)
        raw = m.predict_matrix()
        return raw, np.clip(raw, 0.0, 2.0)

    def _run_als(train_mat: np.ndarray, train_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        m = MaskedALSRecommender(
            n_factors=12, reg_bias=5.0, reg_factors=1.5, n_iters=25, random_state=random_state
        ).fit(train_mat, train_mask)
        return m.predict_collab_matrix(), m.predict_matrix(clip_bounds=(0.0, 2.0))

    def _run_hybrid(train_mat: np.ndarray, train_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        m = HybridLeastSquaresRecommender(
            n_factors=12,
            reg_bias=5.0,
            reg_factors=1.5,
            reg_context=30.0,
            reg_implicit=10.0,
            implicit_weight=6.0,
            context_rank_weight=0.25,
            n_als_iters=20,
            n_outer_iters=3,
            random_state=random_state,
        ).fit(train_mat, train_mask, context_features)
        return m.predict_ranking_matrix(), m.predict_matrix(clip_bounds=(0.0, 2.0))

    model_runners: Dict[str, Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = {
        "Legacy Zero-Filled LS": _run_legacy,
        "Bias Ridge LS": _run_bias,
        "Masked ALS": _run_als,
        "Hybrid Dual LS": _run_hybrid,
    }

    rows: List[dict] = []
    for name, runner in model_runners.items():
        fold_metrics: List[Dict[str, float]] = []
        for train_mask, test_mask in splits:
            train_mat = np.where(train_mask, dataset.rating_matrix, np.nan)
            score_mat, rating_mat = runner(train_mat, train_mask)
            fold_metrics.append(
                evaluate_predictions(
                    pred_score_matrix=score_mat,
                    rating_matrix=dataset.rating_matrix,
                    train_mask=train_mask,
                    test_mask=test_mask,
                    k=k,
                    pred_rating_matrix=rating_mat,
                )
            )
        summary = {"Model": name}
        for metric_name in fold_metrics[0]:
            summary[metric_name] = round(float(np.mean([fm[metric_name] for fm in fold_metrics])), 4)
        rows.append(summary)

    return pd.DataFrame(rows)


def evaluate_pos_basket_pairing(
    items: List,
    interactions: List,
    k: int = 3,
    reg_pairing: float = 5.0,
) -> Dict[str, float]:
    """Evaluate leave-one-order-out POS basket cross-sell (HitRate@K and MRR@K)."""
    from collections import defaultdict
    from quadrals.pos_engine import POSMenuRecommender

    orders: Dict[str, List] = defaultdict(list)
    for rec in interactions:
        if rec.order_id:
            orders[rec.order_id].append(rec)

    multi_orders = [oid for oid, recs in orders.items() if len({r.item_id for r in recs}) >= 2]
    if not multi_orders:
        return {"n_orders": 0.0, f"HitRate@{k}": 0.0, f"MRR@{k}": 0.0}

    hits: List[float] = []
    mrrs: List[float] = []

    for held_oid in multi_orders:
        train_recs = [r for r in interactions if r.order_id != held_oid]
        held_items = sorted({r.item_id for r in orders[held_oid]})
        held_slot = orders[held_oid][0].meal_slot
        engine = POSMenuRecommender(reg_pairing=reg_pairing).fit(items, [], train_recs)

        for target_id in held_items:
            cart_ids = [iid for iid in held_items if iid != target_id]
            recs, _ = engine.recommend(
                user_id=None,
                cart_item_ids=cart_ids,
                meal_slot=held_slot,
                top_n=k,
            )
            ranked_ids = [r.item_id for r in recs]
            if target_id in ranked_ids:
                hits.append(1.0)
                mrrs.append(1.0 / float(ranked_ids.index(target_id) + 1))
            else:
                hits.append(0.0)
                mrrs.append(0.0)

    return {
        "n_orders": float(len(multi_orders)),
        f"HitRate@{k}": round(float(np.mean(hits)), 4),
        f"MRR@{k}": round(float(np.mean(mrrs)), 4),
    }


def main() -> None:
    """Run evaluation on food_rating and export benchmark results."""
    dataset = load_dataset(DEFAULT_DATASET_DIR, rating_target="food_rating")
    context_features, _ = build_pairwise_context(dataset)
    results_df = cross_validate_models(dataset, context_features, n_folds=5, k=5, random_state=42)

    out_path = PROJECT_ROOT / "outputs" / "evaluation_results.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_path, index=False)
    print("=== 5-Fold Cross-Validation Results (food_rating) ===")
    print(results_df.to_string(index=False))
    print(f"\nSaved evaluation results to: {out_path}")


if __name__ == "__main__":
    main()
