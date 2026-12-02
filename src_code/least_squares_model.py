"""CLI entrypoint for generating personalized Least Squares restaurant recommendations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src_code.data_loader import (
    DEFAULT_DATASET_DIR,
    VALID_RATING_TARGETS,
    RestaurantDataset,
    load_dataset,
)
from src_code.features import CONTEXT_FEATURE_NAMES, build_pairwise_context
from src_code.models import (
    BiasLeastSquaresRecommender,
    HybridLeastSquaresRecommender,
    MaskedALSRecommender,
)

_IDX_CUISINE_OVERLAP = CONTEXT_FEATURE_NAMES.index("cuisine_overlap")
_IDX_PAYMENT_MATCH = CONTEXT_FEATURE_NAMES.index("payment_match")
_IDX_BUDGET_COMPAT = CONTEXT_FEATURE_NAMES.index("budget_compatible")

DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "src_code" / "hasil_rekomendasi.csv"


def fit_recommender(
    dataset: RestaurantDataset,
    context_features: np.ndarray,
    model_name: str = "hybrid",
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the selected Least Squares model and return (ranking_scores, rating_predictions)."""
    if model_name == "hybrid":
        model = HybridLeastSquaresRecommender().fit(
            dataset.rating_matrix, dataset.observed_mask, context_features
        )
        return model.predict_ranking_matrix(), model.predict_matrix(clip_bounds=(0.0, 2.0))
    if model_name == "als":
        model = MaskedALSRecommender().fit(dataset.rating_matrix, dataset.observed_mask)
        return model.predict_collab_matrix(), model.predict_matrix(clip_bounds=(0.0, 2.0))
    if model_name == "bias":
        model = BiasLeastSquaresRecommender().fit(dataset.rating_matrix, dataset.observed_mask)
        raw = model.predict_matrix()
        return raw, np.clip(raw, 0.0, 2.0)
    raise ValueError(f"Unsupported model {model_name!r}. Choose from 'hybrid', 'als', 'bias'.")


def recommend_for_user(
    dataset: RestaurantDataset,
    context_features: np.ndarray,
    dist_km: np.ndarray,
    ranking_scores: np.ndarray,
    rating_preds: np.ndarray,
    user_id: str,
    top_n: int = 5,
    max_distance_km: Optional[float] = 50.0,
) -> pd.DataFrame:
    """Return Top-N unvisited restaurant recommendations enriched with metadata."""
    if user_id not in dataset.user_ids:
        raise ValueError(
            f"Unknown userID {user_id!r}. Available range: {dataset.user_ids[0]}..{dataset.user_ids[-1]}"
        )
    if top_n <= 0:
        raise ValueError("top_n must be a positive integer.")

    u_idx = dataset.user_ids.index(user_id)
    unvisited_mask = ~dataset.observed_mask[u_idx]
    candidate_indices = np.where(unvisited_mask)[0]

    if max_distance_km is not None and max_distance_km > 0:
        nearby_indices = candidate_indices[dist_km[u_idx, candidate_indices] <= max_distance_km]
        if len(nearby_indices) > 0:
            candidate_indices = nearby_indices

    user_scores = ranking_scores[u_idx, candidate_indices]
    ranked_pos = np.argsort(user_scores)[::-1][:top_n]
    chosen_indices = candidate_indices[ranked_pos]

    records: List[dict] = []
    for rank, p_idx in enumerate(chosen_indices, start=1):
        place_id = dataset.place_ids[p_idx]
        place_meta = dataset.places_df.loc[place_id]
        ctx_vec = context_features[u_idx, p_idx]

        records.append(
            {
                "Ranking": rank,
                "User_ID": user_id,
                "Place_ID": place_id,
                "Restaurant_Name": place_meta["name_clean"],
                "City": place_meta["city_clean"],
                "Cuisine": place_meta["cuisine_list"],
                "Price": place_meta["price"],
                "Distance_KM": round(float(dist_km[u_idx, p_idx]), 2),
                "Cuisine_Match": bool(ctx_vec[_IDX_CUISINE_OVERLAP] > 0),
                "Payment_Match": bool(ctx_vec[_IDX_PAYMENT_MATCH] >= 1.0),
                "Budget_Match": bool(ctx_vec[_IDX_BUDGET_COMPAT] >= 1.0),
                "Prediksi_Rating": round(float(rating_preds[u_idx, p_idx]), 4),
                "Skor_Rekomendasi": round(float(ranking_scores[u_idx, p_idx]), 4),
            }
        )

    return pd.DataFrame(records)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Generate personalized restaurant recommendations using Least Squares."
    )
    parser.add_argument(
        "--user-id",
        default="U1001",
        help="Target userID (default: U1001). Ignored when --all-users is set.",
    )
    parser.add_argument(
        "--all-users",
        action="store_true",
        help="Generate Top-N recommendations for all users in the dataset.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="Number of recommendations per user (default: 5).",
    )
    parser.add_argument(
        "--target",
        choices=VALID_RATING_TARGETS,
        default="food_rating",
        help="Target rating column (default: food_rating).",
    )
    parser.add_argument(
        "--model",
        choices=("hybrid", "als", "bias"),
        default="hybrid",
        help="Least Squares model variant (default: hybrid).",
    )
    parser.add_argument(
        "--max-distance-km",
        type=float,
        default=50.0,
        help="Maximum candidate distance in km; set 0 to disable filter (default: 50.0).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Path to dataset directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to output CSV file.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    """Run CLI pipeline: load data, fit model, extract recommendations, export CSV."""
    args = build_arg_parser().parse_args(argv)
    max_dist = args.max_distance_km if args.max_distance_km > 0 else None

    dataset = load_dataset(args.dataset_dir, rating_target=args.target)
    context_features, dist_km = build_pairwise_context(dataset)
    ranking_scores, rating_preds = fit_recommender(dataset, context_features, model_name=args.model)

    target_users = dataset.user_ids if args.all_users else [args.user_id]
    frames = [
        recommend_for_user(
            dataset=dataset,
            context_features=context_features,
            dist_km=dist_km,
            ranking_scores=ranking_scores,
            rating_preds=rating_preds,
            user_id=uid,
            top_n=args.top_n,
            max_distance_km=max_dist,
        )
        for uid in target_users
    ]
    result_df = pd.concat(frames, ignore_index=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(args.output, index=False)

    print(
        f"Matriks User-Item: {dataset.rating_matrix.shape} | "
        f"Observed Ratings ({args.target}): {int(dataset.observed_mask.sum())} | "
        f"Model: {args.model}"
    )
    if args.all_users:
        print(f"Generated {len(result_df)} rows for {len(target_users)} users.")
    else:
        print(f"\n--- TOP {args.top_n} REKOMENDASI RESTORAN UNTUK {args.user_id} ---")
        display_cols = [
            "Ranking",
            "Place_ID",
            "Restaurant_Name",
            "City",
            "Cuisine",
            "Distance_KM",
            "Prediksi_Rating",
            "Skor_Rekomendasi",
        ]
        print(result_df[display_cols].to_string(index=False))
    print(f"\n[SUCCESS] Hasil disimpan ke: {args.output}")


if __name__ == "__main__":
    main()
