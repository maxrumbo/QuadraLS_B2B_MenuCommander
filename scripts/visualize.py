"""Reproducible visualization generator for ratings, recommendations, and model benchmarks."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap

from quadrals.data_loader import DEFAULT_DATASET_DIR, load_dataset
from quadrals.features import build_pairwise_context
from scripts.evaluate import cross_validate_models
from scripts.recommend_cli import fit_recommender, recommend_for_user

VIS_DIR = PROJECT_ROOT / "assets" / "charts"


def plot_top_recommendations(
    recs_df: pd.DataFrame, user_id: str, output_path: Path
) -> None:
    """Save horizontal bar chart of Top-N predicted restaurant ratings."""
    ordered = recs_df.sort_values("Ranking", ascending=False).copy()
    labels = [
        f"{row.Restaurant_Name} ({row.Place_ID})\n{row.Cuisine} • {row.Distance_KM:.1f} km"
        for row in ordered.itertuples()
    ]

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=150)
    colors = sns.color_palette("crest", n_colors=len(ordered))
    bars = ax.barh(labels, ordered["Prediksi_Rating"], color=colors, edgecolor="#2c3e50", height=0.62)

    for bar, row in zip(bars, ordered.itertuples()):
        ax.text(
            bar.get_width() + 0.03,
            bar.get_y() + bar.get_height() / 2.0,
            f"Rating: {row.Prediksi_Rating:.2f} | Skor: {row.Skor_Rekomendasi:.2f}",
            va="center",
            fontsize=9,
            color="#1f2937",
        )

    ax.set_xlim(0, max(2.35, float(ordered["Prediksi_Rating"].max()) + 0.65))
    ax.set_xlabel("Prediksi Food Rating (Skala 0 - 2)", fontsize=10, fontweight="bold")
    ax.set_title(
        f"Top {len(ordered)} Rekomendasi Restoran untuk User {user_id} (Hybrid Dual Least Squares)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_user_item_heatmap(
    rating_matrix: np.ndarray,
    observed_mask: np.ndarray,
    user_ids: list[str],
    place_ids: list[int],
    output_path: Path,
    top_k_users: int = 25,
    top_k_places: int = 25,
) -> None:
    """Save heatmap of the densest 25x25 user-restaurant slice, distinguishing unrated vs 0."""
    user_counts = observed_mask.sum(axis=1)
    place_counts = observed_mask.sum(axis=0)
    top_u = np.argsort(user_counts)[::-1][:top_k_users]
    top_p = np.argsort(place_counts)[::-1][:top_k_places]

    sub_matrix = rating_matrix[np.ix_(top_u, top_p)]
    sub_mask = ~observed_mask[np.ix_(top_u, top_p)]
    u_labels = [user_ids[i] for i in top_u]
    p_labels = [str(place_ids[j]) for j in top_p]

    cmap = ListedColormap(["#d95f5f", "#f0b45b", "#3d8b6f"])
    cmap.set_bad(color="#f3f4f6")

    fig, ax = plt.subplots(figsize=(13, 7.2), dpi=150)
    hm = sns.heatmap(
        sub_matrix,
        mask=sub_mask,
        cmap=cmap,
        vmin=-0.5,
        vmax=2.5,
        linewidths=0.5,
        linecolor="#e5e7eb",
        xticklabels=p_labels,
        yticklabels=u_labels,
        cbar_kws={"ticks": [0, 1, 2], "label": "Food Rating (Abu = Belum Dirating)"},
        ax=ax,
    )
    colorbar = hm.collections[0].colorbar
    colorbar.set_ticklabels(["0 (Rendah)", "1 (Sedang)", "2 (Tinggi)"])

    ax.set_xlabel("Place ID (Top 25 Restoran Paling Sering Dirating)", fontsize=10, fontweight="bold")
    ax.set_ylabel("User ID (Top 25 User Paling Aktif)", fontsize=10, fontweight="bold")
    ax.set_title(
        "Heatmap Rating Makanan Matriks User-Item (Rating 0 vs Belum Dirating Terpisah)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(eval_df: pd.DataFrame, output_path: Path) -> None:
    """Save 2-panel comparison of rating error (RMSE/MAE) and Top-5 ranking metrics."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)

    err_df = eval_df.melt(
        id_vars="Model", value_vars=["RMSE", "MAE"], var_name="Metric", value_name="Score"
    )
    sns.barplot(data=err_df, x="Model", y="Score", hue="Metric", palette="flare", ax=axes[0])
    axes[0].set_title("Error Prediksi Rating (Lebih Rendah Lebih Baik)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Error")
    axes[0].tick_params(axis="x", rotation=18)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.3f", fontsize=8, padding=2)

    rank_df = eval_df.melt(
        id_vars="Model",
        value_vars=["NDCG@5", "HitRate@5"],
        var_name="Metric",
        value_name="Score",
    )
    sns.barplot(data=rank_df, x="Model", y="Score", hue="Metric", palette="crest", ax=axes[1])
    axes[1].set_title("Kualitas Ranking Top-5 (Lebih Tinggi Lebih Baik)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Skor (0 - 1)")
    axes[1].set_ylim(0, min(1.0, float(rank_df["Score"].max()) + 0.12))
    axes[1].tick_params(axis="x", rotation=18)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.3f", fontsize=8, padding=2)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Evaluasi Cross-Validation 5-Fold Model Least Squares (food_rating)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Generate all charts in visualization/ and refresh default output CSV."""
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(DEFAULT_DATASET_DIR, rating_target="food_rating")
    context_features, dist_km = build_pairwise_context(dataset)

    ranking_scores, rating_preds = fit_recommender(dataset, context_features, model_name="hybrid")
    recs = recommend_for_user(
        dataset=dataset,
        context_features=context_features,
        dist_km=dist_km,
        ranking_scores=ranking_scores,
        rating_preds=rating_preds,
        user_id="U1001",
        top_n=5,
        max_distance_km=50.0,
    )

    eval_path = PROJECT_ROOT / "outputs" / "evaluation_results.csv"
    if eval_path.exists():
        eval_df = pd.read_csv(eval_path)
    else:
        eval_df = cross_validate_models(dataset, context_features, n_folds=5, k=5, random_state=42)
        eval_path.parent.mkdir(parents=True, exist_ok=True)
        eval_df.to_csv(eval_path, index=False)

    plot_top_recommendations(recs, "U1001", VIS_DIR / "top_recommendations.png")
    plot_user_item_heatmap(
        dataset.rating_matrix,
        dataset.observed_mask,
        dataset.user_ids,
        dataset.place_ids,
        VIS_DIR / "user_item_heatmap.png",
    )
    plot_model_comparison(eval_df, VIS_DIR / "model_comparison.png")
    print(f"[SUCCESS] Visualisasi berhasil dibuat di: {VIS_DIR}")


if __name__ == "__main__":
    main()
