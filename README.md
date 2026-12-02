<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/logo_banner_dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/brand/logo_banner.svg" />
  <img src="assets/brand/logo_banner.svg" alt="QuadraLS Logo" width="340" />
</picture>

**Regularized Least Squares recommendation engine & multi-tenant B2B POS Menu API.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-B2B%20API-009688?style=flat-square&logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20JSONB-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-7%20Cache%20%26%20Queue-DC382D?style=flat-square&logo=redis&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-22%20Passing-22C55E?style=flat-square&logo=pytest&logoColor=white)

</div>

---

## POS Sandbox Preview

![QuadraLS POS Menu Recommender Preview](assets/screenshots/sandbox_preview.png)

---

## Architecture

```mermaid
flowchart LR
    POS["POS / QR-Menu"] -->|"X-API-Key"| API["FastAPI (:8000)"]
    API --> Redis["Redis 7 (Cache & Queue)"]
    API --> PG["PostgreSQL 16 (JSONB)"]
    API --> Engine["QuadraLS Core (ALS, Ridge, EASE)"]
    Redis --> Worker["Async Worker"]
    Worker --> PG
    Worker --> Artifacts[(".npz Artifacts")]
    Engine --> Artifacts
```

---

## Visual Results

### Model Benchmark (5-Fold CV on `food_rating`)

![Model comparison](assets/charts/model_comparison.png)

| Model | RMSE ↓ | MAE ↓ | NDCG@5 ↑ | HitRate@5 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Legacy Zero-Filled LS | 1.4140 | 1.1847 | 0.1217 | 0.2100 |
| Bias Ridge LS | 0.6743 | 0.5696 | 0.0310 | 0.0574 |
| Masked ALS | 0.6980 | 0.5908 | 0.0570 | 0.1245 |
| **Hybrid Dual LS** | **0.7013** | **0.5918** | **0.2853** | **0.5174** |

### Top-5 Recommendations & User-Item Matrix

| Top-5 Recommendations | User-Item Rating Heatmap |
| :---: | :---: |
| ![Top-5 Recommendations](assets/charts/top_recommendations.png) | ![User-Item Rating Heatmap](assets/charts/user_item_heatmap.png) |

---

## Quick Start

```powershell
# 1. Start PostgreSQL, Redis, FastAPI, and Worker
Copy-Item .env.example .env
docker compose up --build -d

# 2. Seed demo Indonesian cafe POS data & train model (auto-reads .env)
python scripts/seed_demo.py
```

- **POS Sandbox UI:** `http://127.0.0.1:8000/sandbox`
- **API Docs (Swagger):** `http://127.0.0.1:8000/docs`
- **Health / Metrics:** `http://127.0.0.1:8000/health` · `http://127.0.0.1:8000/metrics`

---

## POS Cross-Sell Example

```bash
curl -X POST "http://127.0.0.1:8000/v1/recommend" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: pos_live_YOUR_KEY" \
  -d '{"cart_item_ids": ["M01"], "meal_slot": "morning", "top_n": 3}'
```

---

<details>
<summary><strong>API Endpoints, Local CLI & Project Layout</strong></summary>

### Endpoints

| Endpoint | Auth | Role |
| --- | --- | --- |
| `POST /v1/admin/tenants` | `X-Admin-Secret` | Create tenant & API key |
| `POST /v1/items/upsert` · `GET /v1/items` | `X-API-Key` | Sync / list POS menu |
| `POST /v1/users/upsert` · `POST /v1/interactions` | `X-API-Key` | Sync users & orders |
| `POST /v1/model/train` · `GET /v1/model/jobs/{run_id}` | `X-API-Key` | Sync or async (`?async_mode=true`) training |
| `POST /v1/recommend` · `POST /v1/feedback` | `X-API-Key` | Recommendations & conversion tracking |
| `GET /v1/analytics/summary` | `X-API-Key` | CTR, conversion rate & p95 latency |

### Local Commands

```bash
pip install -r requirements.txt
python scripts/recommend_cli.py --user-id U1001 --top-n 5
python scripts/evaluate.py
python scripts/visualize.py
pytest -v
```

### Layout

- `quadrals/` — Core Least Squares engine (`models.py`, `pos_engine.py`, `features.py`, `artifacts.py`, `schemas.py`, `data_loader.py`, `adapters/`)
- `api/` — Multi-tenant FastAPI service, PostgreSQL (`JSONB`) models, Redis cache/queue & async worker
- `alembic/` — PostgreSQL database migrations
- `web/` — Interactive POS Sandbox web UI (`index.html`)
- `scripts/` — CLI runners (`seed_demo.py`, `recommend_cli.py`, `evaluate.py`, `visualize.py`)
- `assets/` — Brand logos (`brand/`), evaluation charts (`charts/`), UI preview (`screenshots/`)
- `data/` — UCI restaurant benchmark CSVs (`uci/`) & POS demo catalog (`samples/pos_cafe.json`)
- `tests/` — 22 automated tests (`pytest`)

</details>
