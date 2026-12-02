# Least Squares Food Recommendation

A food and restaurant recommendation system built with regularized **Least Squares** linear algebra techniques on the UCI *Restaurant & Consumer Data* dataset (`138` users, `130` restaurants, `1,161` ratings).

## Project Overview

- **Full 9-file data pipeline** (`src_code/data_loader.py` & `src_code/features.py`): Integrates explicit ratings (`rating_final.csv`) with restaurant attributes, cuisines, accepted payments, parking, operating hours, and user profiles. Properly separates explicit `0` ratings (`266` entries) from unrated `NaN` pairs.
- **Regularized Least Squares models** (`src_code/models.py`):
  - **Bias Ridge LS**: Closed-form Ridge Least Squares estimating $\mu + b_u + b_i$ over observed entries.
  - **Masked ALS**: Alternating Least Squares with user/item bias terms solved on observed ratings only.
  - **Hybrid Dual LS** *(default)*: Combines contextual Ridge + Masked ALS rating prediction with user-space implicit co-visitation Ridge Least Squares and contextual compatibility signals (Haversine distance, cuisine Jaccard match, and budget compatibility).
- **CLI & Enriched Export** (`src_code/least_squares_model.py`): Supports selecting `--user-id`, `--all-users`, `--top-n`, `--target` (`food_rating`, `rating`, `service_rating`), `--model`, and `--max-distance-km` from any working directory.
- **Offline Evaluation & Visualization** (`src_code/evaluate.py`, `src_code/visualize.py`): 5-fold per-user cross-validation with RMSE, MAE, Precision@5, Recall@5, NDCG@5, and HitRate@5.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Generate Top-5 recommendations for a single user (default `U1001`):

```bash
python src_code/least_squares_model.py --user-id U1001 --top-n 5
```

Generate Top-5 recommendations for all `138` users and export to a custom path:

```bash
python src_code/least_squares_model.py --all-users --top-n 5 --output src_code/hasil_rekomendasi.csv
```

Run 5-fold cross-validation benchmark and regenerate visualizations:

```bash
python src_code/evaluate.py
python src_code/visualize.py
```

Run automated tests:

```bash
pytest -v
```

## Model Evaluation (5-Fold Cross-Validation on `food_rating`)

| Model | RMSE | MAE | Precision@5 | Recall@5 | NDCG@5 | HitRate@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy Zero-Filled LS | 1.4140 | 1.1847 | 0.0441 | 0.1713 | 0.1217 | 0.2100 |
| Bias Ridge LS | 0.6743 | 0.5696 | 0.0115 | 0.0431 | 0.0310 | 0.0574 |
| Masked ALS | 0.6980 | 0.5908 | 0.0249 | 0.0803 | 0.0570 | 0.1245 |
| **Hybrid Dual LS** | **0.7013** | **0.5918** | **0.1152** | **0.3864** | **0.2853** | **0.5174** |

## Visualization

- **Top-5 Recommendations (`visualization/bar chart.png`)**: Predicted food ratings (`0–2` scale), ranking scores, cuisines, and distances for user `U1001`.
- **User-Item Matrix Heatmap (`visualization/heatmap.png`)**: Top-25 most active users × Top-25 most rated restaurants, clearly separating explicit `0` ratings from unrated cells.
- **Model Comparison (`visualization/model_comparison.png`)**: Rating prediction error (`RMSE`, `MAE`) and Top-5 ranking performance (`NDCG@5`, `HitRate@5`).

![Bar chart](visualization/bar%20chart.png)

![Heatmap](visualization/heatmap.png)

![Model comparison](visualization/model_comparison.png)

## Repository Structure

- `dataset/`: Raw restaurant, consumer, and rating CSV files (9 datasets + `dataset/README`).
- `src_code/data_loader.py`: CSV loader, missing-value normalization, and masked rating matrix builder.
- `src_code/features.py`: Pairwise contextual feature extractor (Haversine distance, cuisine, payment, budget, ambience, smoking, alcohol, dress, parking, hours).
- `src_code/models.py`: `LegacyZeroFilledLeastSquares`, `BiasLeastSquaresRecommender`, `MaskedALSRecommender`, and `HybridLeastSquaresRecommender`.
- `src_code/least_squares_model.py`: Main CLI script for generating recommendations.
- `src_code/evaluate.py`: 5-fold cross-validation benchmark script (`src_code/evaluation_results.csv`).
- `src_code/visualize.py`: Chart generator writing PNG outputs into `visualization/`.
- `src_code/hasil_rekomendasi.csv`: Default recommendation output for `U1001`.
- `tests/test_recommender.py`: Automated `pytest` suite (`9` tests).
- `visualization/`: Saved PNG charts.
