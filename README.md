# Least Squares Food & POS Menu Recommendation Platform

A regularized **Least Squares** food and restaurant recommendation platform combining:
1. **Core Linear Algebra Recommender Engine (`src_code/`)** — Masked ALS, Contextual Ridge Least Squares, Implicit Co-visitation Ridge Least Squares, and closed-form **EASE^R** item-to-item basket pairing for POS add-on / cross-sell recommendations.
2. **Multi-Tenant B2B POS Menu Recommendation API (`api/`)** — FastAPI + PostgreSQL (`JSONB` + Alembic) + Redis cache/queue + async training worker + API key authentication + conversion analytics + interactive POS Sandbox UI.

---

## Quick Start (B2B POS API with Docker + PostgreSQL + Redis)

1. Copy environment template and start the full stack (`postgres`, `redis`, `api`, `worker`):

```bash
cp .env.example .env
docker compose up --build -d
```

2. Seed the Indonesian cafe POS demo catalog (`dataset/sample_pos_cafe.json`) and train its model:

```bash
python sandbox/seed_demo.py --base-url http://127.0.0.1:8000
```

3. Open the interactive interfaces:
   - **POS Kasir Sandbox UI:** `http://127.0.0.1:8000/sandbox`
   - **Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`
   - **Health & Metrics:** `http://127.0.0.1:8000/health` and `http://127.0.0.1:8000/metrics`

### Example API Request (Walk-In POS Basket Cross-Sell)

```bash
curl -X POST "http://127.0.0.1:8000/v1/recommend" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: pos_live_YOUR_KEY" \
  -d '{
    "cart_item_ids": ["M01"],
    "meal_slot": "morning",
    "price_max": 35000,
    "top_n": 5
  }'
```

---

## Core Engine & UCI Benchmark Usage (Local Python)

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the UCI CLI recommender, 5-fold cross-validation benchmark, and visualization generator:

```bash
python src_code/least_squares_model.py --user-id U1001 --top-n 5
python src_code/evaluate.py
python src_code/visualize.py
```

Run the full automated test suite (core engine + POS engine + FastAPI multi-tenant API):

```bash
pytest -v
```

*(Set `TEST_DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/pos_recommender` to run API integration tests directly against PostgreSQL.)*

---

## Model Evaluation (5-Fold Cross-Validation on UCI `food_rating`)

| Model | RMSE | MAE | Precision@5 | Recall@5 | NDCG@5 | HitRate@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy Zero-Filled LS | 1.4140 | 1.1847 | 0.0441 | 0.1713 | 0.1217 | 0.2100 |
| Bias Ridge LS | 0.6743 | 0.5696 | 0.0115 | 0.0431 | 0.0310 | 0.0574 |
| Masked ALS | 0.6980 | 0.5908 | 0.0249 | 0.0803 | 0.0570 | 0.1245 |
| **Hybrid Dual LS** | **0.7013** | **0.5918** | **0.1152** | **0.3864** | **0.2853** | **0.5174** |

## Visualizations

![Bar chart](visualization/bar%20chart.png)

![Heatmap](visualization/heatmap.png)

![Model comparison](visualization/model_comparison.png)

---

## Repository Structure

- `src_code/` — Pure Python/NumPy/SciPy recommendation engine:
  - `schemas.py` — Generic POS menu, user profile, interaction, and recommendation schemas.
  - `adapters/uci_adapter.py` — Adapter mapping the 9 UCI CSV datasets into generic schemas.
  - `features.py` — UCI contextual features and POS menu features (optional location, tags/categories, budget).
  - `models.py` — `LegacyZeroFilledLeastSquares`, `BiasLeastSquaresRecommender`, `MaskedALSRecommender`, `HybridLeastSquaresRecommender`.
  - `pos_engine.py` — `ItemPairingLeastSquares` (EASE^R basket cross-sell) and `POSMenuRecommender` (cold-start, walk-in, meal-slot lift, explainability).
  - `artifacts.py` — Fast `.npz` + `manifest.json` model persistence.
  - `least_squares_model.py`, `evaluate.py`, `visualize.py` — CLI, 5-fold CV benchmark, and chart generator.
- `api/` — Multi-tenant B2B FastAPI service:
  - `main.py`, `config.py`, `schemas.py`, `security.py`, `observability.py`, `worker.py`
  - `db/models.py`, `db/session.py` — SQLAlchemy 2.x PostgreSQL (`JSONB`) schema & sessions.
  - `services/cache.py`, `services/recommender_service.py` — Redis/in-memory cache, rate limiter, tenant-isolated training & analytics.
- `alembic/` — PostgreSQL database migrations (`0001_initial_schema`).
- `sandbox/` — Interactive POS cashier demo UI (`index.html`) and demo seeding script (`seed_demo.py`).
- `dataset/` — 9 UCI restaurant CSV files + `sample_pos_cafe.json`.
- `tests/` — Automated `pytest` suite (`test_recommender.py`, `test_pos_engine.py`, `test_api_service.py`).
- `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` — Containerization & PostgreSQL CI pipeline.
