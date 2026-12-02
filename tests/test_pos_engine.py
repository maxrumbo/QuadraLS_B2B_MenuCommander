"""Tests for Phase 1 generic POS menu engine, basket pairing, cold-start, and artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src_code.adapters.uci_adapter import load_uci_as_generic
from src_code.artifacts import load_model_bundle, save_model_bundle
from src_code.data_loader import DEFAULT_DATASET_DIR
from src_code.pos_engine import POSMenuRecommender
from src_code.schemas import CatalogItem, InteractionRecord, UserEntity


def _load_sample_pos():
    raw = json.loads((DEFAULT_DATASET_DIR / "sample_pos_cafe.json").read_text(encoding="utf-8"))
    items = [
        CatalogItem(
            item_id=x["item_id"],
            name=x["name"],
            categories=frozenset(x.get("categories", [])),
            tags=frozenset(x.get("tags", [])),
            price=x.get("price"),
            available=bool(x.get("available", True)),
        )
        for x in raw["items"]
    ]
    users = [
        UserEntity(
            user_id=u["user_id"],
            max_price=u.get("max_price"),
            preferred_categories=frozenset(u.get("preferred_categories", [])),
            preferred_tags=frozenset(u.get("preferred_tags", [])),
        )
        for u in raw["users"]
    ]
    interactions = [
        InteractionRecord(
            user_id=r["user_id"],
            item_id=r["item_id"],
            event_type=r.get("event_type", "order"),
            order_id=r.get("order_id"),
            meal_slot=r.get("meal_slot"),
        )
        for r in raw["interactions"]
    ]
    return items, users, interactions


def test_uci_adapter_preserves_counts_and_fits_pos_engine() -> None:
    items, users, interactions = load_uci_as_generic()
    assert len(items) == 130
    assert len(users) == 138
    assert len(interactions) == 1161

    engine = POSMenuRecommender(n_factors=6, n_als_iters=10).fit(items, users, interactions)
    recs, mode = engine.recommend(user_id="U1001", top_n=5, max_distance_km=50.0, exclude_interacted=True)
    assert mode == "personalized_hybrid"
    assert len(recs) == 5
    assert all(r.distance_km is not None and r.distance_km <= 50.0 for r in recs)
    assert all(len(r.reasons) >= 1 for r in recs)


def test_pos_walk_in_basket_cross_sell_and_availability() -> None:
    items, users, interactions = _load_sample_pos()
    engine = POSMenuRecommender().fit(items, users, interactions)

    # Walk-in customer (no user_id) ordering Es Kopi Susu Gula Aren (M01) in the morning.
    recs, mode = engine.recommend(
        user_id=None,
        cart_item_ids=["M01"],
        meal_slot="morning",
        top_n=5,
    )
    assert mode == "basket_pairing"
    assert len(recs) == 5

    rec_ids = [r.item_id for r in recs]
    assert "M01" not in rec_ids  # Cart item excluded
    assert "M15" not in rec_ids  # Out-of-stock item (available=False) excluded
    assert "M05" in rec_ids[:2]  # Butter Croissant frequently co-ordered with M01
    assert all(r.distance_km is None for r in recs)

    top_m05 = next(r for r in recs if r.item_id == "M05")
    assert any("Es Kopi Susu Gula Aren" in reason for reason in top_m05.reasons)


def test_pos_cold_start_guest_and_price_filter() -> None:
    items, users, interactions = _load_sample_pos()
    engine = POSMenuRecommender().fit(items, users, interactions)

    guest = UserEntity(
        user_id="guest_new",
        max_price=40000.0,
        preferred_categories=frozenset({"main_course"}),
        preferred_tags=frozenset({"spicy"}),
    )
    recs, mode = engine.recommend(
        guest_profile=guest,
        meal_slot="lunch",
        price_max=40000.0,
        required_categories=["main_course"],
        top_n=5,
    )
    assert mode == "cold_start_contextual"
    assert len(recs) >= 2
    assert all(r.price is not None and r.price <= 40000.0 for r in recs)
    assert all("main_course" in r.categories for r in recs)
    assert recs[0].item_id in {"M09", "M10"}


def test_pos_artifact_round_trip_exact_match(tmp_path: Path) -> None:
    items, users, interactions = _load_sample_pos()
    engine = POSMenuRecommender().fit(items, users, interactions)

    before_recs, before_mode = engine.recommend(
        user_id="C001", cart_item_ids=["M01"], meal_slot="morning", top_n=5
    )

    bundle_dir = save_model_bundle(engine, tmp_path / "bundle_v1", metadata={"tenant": "demo"})
    assert (bundle_dir / "weights.npz").exists()
    assert (bundle_dir / "manifest.json").exists()

    loaded = load_model_bundle(bundle_dir)
    after_recs, after_mode = loaded.recommend(
        user_id="C001", cart_item_ids=["M01"], meal_slot="morning", top_n=5
    )

    assert before_mode == after_mode == "personalized_hybrid"
    assert [r.item_id for r in before_recs] == [r.item_id for r in after_recs]
    np.testing.assert_allclose(
        [r.rank_score for r in before_recs],
        [r.rank_score for r in after_recs],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        [r.predicted_rating for r in before_recs],
        [r.predicted_rating for r in after_recs],
        atol=1e-6,
    )


def test_zero_interaction_catalog_cold_start_fallback() -> None:
    items, users, _ = _load_sample_pos()
    engine = POSMenuRecommender().fit(items, users, interactions=[])
    recs, mode = engine.recommend(
        guest_profile=UserEntity(
            user_id="walk_in",
            max_price=25000.0,
            preferred_categories=frozenset({"coffee"}),
        ),
        top_n=3,
    )
    assert mode == "cold_start_contextual"
    assert len(recs) == 3
    assert "M15" not in [r.item_id for r in recs]


def test_evaluate_pos_basket_pairing_and_seed_env(tmp_path: Path) -> None:
    from sandbox.seed_demo import resolve_env_value
    from src_code.evaluate import evaluate_pos_basket_pairing

    items, _, interactions = _load_sample_pos()
    metrics = evaluate_pos_basket_pairing(items, interactions, k=3)
    assert metrics["n_orders"] == 13.0
    assert 0.0 < metrics["HitRate@3"] <= 1.0
    assert 0.0 < metrics["MRR@3"] <= 1.0

    fake_env = tmp_path / ".env"
    fake_env.write_text("# comment\nADMIN_SECRET=custom-secret-123\n", encoding="utf-8")
    assert resolve_env_value("ADMIN_SECRET", "fallback", env_path=fake_env) == "custom-secret-123"
