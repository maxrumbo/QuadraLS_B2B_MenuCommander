"""Model artifact persistence (.npz weights + manifest.json) for fast inference."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from quadrals.pos_engine import POSMenuRecommender
from quadrals.schemas import CatalogItem, UserEntity

ARTIFACT_SCHEMA_VERSION = "1.0"


def _serialize_item(item: CatalogItem) -> Dict[str, Any]:
    return {
        "item_id": item.item_id,
        "name": item.name,
        "categories": sorted(item.categories),
        "tags": sorted(item.tags),
        "price": item.price,
        "price_tier": item.price_tier,
        "available": item.available,
        "latitude": item.latitude,
        "longitude": item.longitude,
        "attributes": dict(item.attributes),
    }


def _deserialize_item(payload: Dict[str, Any]) -> CatalogItem:
    return CatalogItem(
        item_id=str(payload["item_id"]),
        name=str(payload["name"]),
        categories=frozenset(payload.get("categories", [])),
        tags=frozenset(payload.get("tags", [])),
        price=payload.get("price"),
        price_tier=payload.get("price_tier"),
        available=bool(payload.get("available", True)),
        latitude=payload.get("latitude"),
        longitude=payload.get("longitude"),
        attributes=dict(payload.get("attributes", {})),
    )


def _serialize_user(user: UserEntity) -> Dict[str, Any]:
    return {
        "user_id": user.user_id,
        "budget_tier": user.budget_tier,
        "max_price": user.max_price,
        "preferred_categories": sorted(user.preferred_categories),
        "preferred_tags": sorted(user.preferred_tags),
        "latitude": user.latitude,
        "longitude": user.longitude,
        "attributes": dict(user.attributes),
    }


def _deserialize_user(payload: Dict[str, Any]) -> UserEntity:
    return UserEntity(
        user_id=str(payload["user_id"]),
        budget_tier=payload.get("budget_tier"),
        max_price=payload.get("max_price"),
        preferred_categories=frozenset(payload.get("preferred_categories", [])),
        preferred_tags=frozenset(payload.get("preferred_tags", [])),
        latitude=payload.get("latitude"),
        longitude=payload.get("longitude"),
        attributes=dict(payload.get("attributes", {})),
    )


def save_model_bundle(
    model: POSMenuRecommender,
    output_dir: Path | str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Persist a fitted POSMenuRecommender into output_dir (weights.npz + manifest.json)."""
    if not model.is_fitted_:
        raise RuntimeError("Cannot save an unfitted POSMenuRecommender.")

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        target_dir / "weights.npz",
        item_prior=model.item_prior_,
        item_counts=model.item_counts_,
        user_bias=model.user_bias_,
        item_bias=model.item_bias_,
        user_factors=model.user_factors_,
        item_factors=model.item_factors_,
        implicit_affinity=model.implicit_affinity_,
        observed_mask=model.observed_mask_,
        feature_mean=model.feature_mean_,
        feature_std=model.feature_std_,
        context_weights=model.context_weights_,
        pairing_weights=model.pairing_weights_,
        meal_slot_lift=model.meal_slot_lift_,
    )

    manifest = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "global_mean": model.global_mean_,
        "hyperparams": {
            "n_factors": model.n_factors,
            "reg_bias": model.reg_bias,
            "reg_factors": model.reg_factors,
            "reg_context": model.reg_context,
            "reg_implicit": model.reg_implicit,
            "reg_pairing": model.reg_pairing,
            "prior_strength": model.prior_strength,
            "implicit_weight": model.implicit_weight,
            "pairing_weight": model.pairing_weight,
            "context_weight": model.context_weight,
            "meal_slot_weight": model.meal_slot_weight,
            "n_als_iters": model.n_als_iters,
            "random_state": model.random_state,
        },
        "user_ids": model.user_ids_,
        "items": [_serialize_item(it) for it in model.items_],
        "users": [_serialize_user(model.users_by_id_[uid]) for uid in model.user_ids_],
        "metadata": metadata or {},
    }
    (target_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return target_dir


def load_model_bundle(bundle_dir: Path | str) -> POSMenuRecommender:
    """Load a persisted POSMenuRecommender artifact ready for immediate inference."""
    src_dir = Path(bundle_dir)
    manifest_path = src_dir / "manifest.json"
    weights_path = src_dir / "weights.npz"
    if not manifest_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Incomplete model bundle in {src_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hp = manifest["hyperparams"]
    model = POSMenuRecommender(**hp)

    model.global_mean_ = float(manifest["global_mean"])
    model.items_ = [_deserialize_item(p) for p in manifest["items"]]
    model.item_id_to_idx_ = {it.item_id: idx for idx, it in enumerate(model.items_)}
    model.user_ids_ = list(manifest["user_ids"])
    model.user_id_to_idx_ = {uid: idx for idx, uid in enumerate(model.user_ids_)}
    model.users_by_id_ = {u["user_id"]: _deserialize_user(u) for u in manifest["users"]}

    with np.load(weights_path) as arrays:
        model.item_prior_ = arrays["item_prior"]
        model.item_counts_ = arrays["item_counts"]
        model.user_bias_ = arrays["user_bias"]
        model.item_bias_ = arrays["item_bias"]
        model.user_factors_ = arrays["user_factors"]
        model.item_factors_ = arrays["item_factors"]
        model.implicit_affinity_ = arrays["implicit_affinity"]
        model.observed_mask_ = arrays["observed_mask"]
        model.feature_mean_ = arrays["feature_mean"]
        model.feature_std_ = arrays["feature_std"]
        model.context_weights_ = arrays["context_weights"]
        model.pairing_weights_ = arrays["pairing_weights"]
        model.meal_slot_lift_ = arrays["meal_slot_lift"]

    model.is_fitted_ = True
    return model
