<div align="center">

# Least Squares Food & POS Menu Recommender

**Regularized Least Squares recommendation engine & multi-tenant B2B POS Menu API.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-B2B%20API-009688?style=flat-square&logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20JSONB-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-7%20Cache%20%26%20Queue-DC382D?style=flat-square&logo=redis&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-19%20Passing-22C55E?style=flat-square&logo=pytest&logoColor=white)

</div>

---

## Architecture

```mermaid
flowchart LR
    POS["POS / QR-Menu"] -->|"X-API-Key"| API["FastAPI (:8000)"]
    API --> Redis["Redis 7 (Cache & Queue)"]
    API --> PG["PostgreSQL 16 (JSONB)"]
    API --> Engine["Least Squares Core (ALS, Ridge, EASE)"]
    Redis --> Worker["Async Worker"]
    Worker --> PG
    Worker --> Artifacts[(".npz Artifacts")]
    Engine --> Artifacts
```

---

## Visual Results

### Model Benchmark (5-Fold CV on `food_rating`)
![Model comparison](visualization/model_comparison.png)

| Model | RMSE ↓ | MAE ↓ | NDCG@5 ↑ | HitRate@5 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Legacy Zero-Filled LS | 1.4140 | 1.1847 | 0.1217 | 0.2100 |
| Bias Ridge LS | 0.6743 | 0.5696 | 0.0310 | 0.0574 |
| Masked ALS | 0.6980 | 0.5908 | 0.0570 | 0.1245 |
| **Hybrid Dual LS** | **0.7013** | **0.5918** | **0.2853** | **0.5174** |

### Top-5 Recommendations & User-Item Matrix

| Top-5 Recommendations | User-Item Rating Heatmap |
| :---: | :---: |
| ![Bar chart](visualization/bar%20chart.png) | ![Heatmap](visualization/heatmap.png) |

---

## Quick Start

```powershell
# 1. Start PostgreSQL, Redis, FastAPI, and Worker
Copy-Item .env.example .env
docker compose up --build -d

# 2. Seed demo Indonesian cafe POS data & train model
python sandbox/seed_demo.py --base-url http://127.0.0.1:8000 --admin-secret change-this-admin-secret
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
python src_code/least_squares_model.py --user-id U1001 --top-n 5
python src_code/evaluate.py
python src_code/visualize.py
pytest -v
```

### Layout
- `src_code/` — Least Squares core (`models.py`, `pos_engine.py`, `features.py`, `artifacts.py`, `evaluate.py`, `visualize.py`)
- `api/` — Multi-tenant FastAPI + PostgreSQL (`JSONB`) + Redis worker
- `alembic/` — PostgreSQL migrations
- `sandbox/` — Interactive POS UI (`index.html`) & seed script (`seed_demo.py`)
- `dataset/` — UCI restaurant CSVs + `sample_pos_cafe.json`
- `tests/` — 19 automated tests (`pytest`)

</details>
