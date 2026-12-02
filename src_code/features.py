"""Contextual feature extraction for (user, restaurant) pairs."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from src_code.data_loader import RestaurantDataset
from src_code.schemas import CatalogItem, UserEntity

EARTH_RADIUS_KM = 6371.0
PRICE_LEVEL = {"low": 0.0, "medium": 1.0, "high": 2.0}

POS_FEATURE_NAMES: Tuple[str, ...] = (
    "category_jaccard",
    "tag_jaccard",
    "budget_compatible",
    "price_affinity",
    "inv_log_dist",
    "is_nearby_50km",
)

CONTEXT_FEATURE_NAMES: Tuple[str, ...] = (
    "inv_log_dist",
    "is_nearby_50km",
    "cuisine_jaccard",
    "cuisine_overlap",
    "payment_match",
    "budget_compatible",
    "budget_price_gap",
    "smoking_compatible",
    "alcohol_compatible",
    "dress_compatible",
    "ambience_compatible",
    "parking_for_car",
    "open_weekend",
)


def compute_haversine_matrix(
    user_lat: np.ndarray,
    user_lon: np.ndarray,
    place_lat: np.ndarray,
    place_lon: np.ndarray,
) -> np.ndarray:
    """Compute pairwise Haversine distances in kilometers of shape (n_users, n_places)."""
    u_lat = np.radians(user_lat)[:, None]
    u_lon = np.radians(user_lon)[:, None]
    p_lat = np.radians(place_lat)[None, :]
    p_lon = np.radians(place_lon)[None, :]

    dlat = p_lat - u_lat
    dlon = p_lon - u_lon
    a = np.sin(dlat / 2.0) ** 2 + np.cos(u_lat) * np.cos(p_lat) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def _is_smoking_compatible(user_smoker: str, smoking_area: str) -> float:
    if user_smoker == "unknown" or smoking_area == "unknown":
        return 0.5
    if user_smoker == "false":
        return 1.0 if smoking_area in {"none", "not permitted"} else 0.25
    return 1.0 if smoking_area in {"permitted", "section", "only at bar"} else 0.0


def _is_alcohol_compatible(drink_level: str, place_alcohol: str) -> float:
    if drink_level == "unknown" or place_alcohol == "unknown":
        return 0.5
    if drink_level == "abstemious":
        return 1.0 if place_alcohol == "no_alcohol_served" else 0.4
    if drink_level == "social drinker":
        return 1.0 if place_alcohol in {"wine-beer", "full_bar"} else 0.5
    return 1.0 if place_alcohol != "no_alcohol_served" else 0.6


def _is_dress_compatible(dress_pref: str, dress_code: str) -> float:
    if dress_pref in {"unknown", "no preference"} or dress_code == "unknown":
        return 1.0
    if dress_pref == dress_code:
        return 1.0
    if dress_pref == "elegant" and dress_code == "formal":
        return 1.0
    if {dress_pref, dress_code} <= {"informal", "casual"}:
        return 0.8
    return 0.2


def _is_ambience_compatible(user_ambience: str, place_ambience: str) -> float:
    if user_ambience == "unknown" or place_ambience == "unknown":
        return 0.5
    if user_ambience == "family" and place_ambience == "familiar":
        return 1.0
    if user_ambience == "solitary" and place_ambience == "quiet":
        return 1.0
    if user_ambience == "friends" and place_ambience == "familiar":
        return 0.75
    return 0.4


def build_pairwise_context(
    dataset: RestaurantDataset,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build (n_users, n_places, n_features) contextual feature tensor and distance matrix."""
    n_users = len(dataset.user_ids)
    n_places = len(dataset.place_ids)

    dist_km = compute_haversine_matrix(
        dataset.users_df["latitude"].to_numpy(dtype=np.float64),
        dataset.users_df["longitude"].to_numpy(dtype=np.float64),
        dataset.places_df["latitude"].to_numpy(dtype=np.float64),
        dataset.places_df["longitude"].to_numpy(dtype=np.float64),
    )

    features = np.zeros((n_users, n_places, len(CONTEXT_FEATURE_NAMES)), dtype=np.float64)

    user_rows = dataset.users_df.to_dict("index")
    place_rows = dataset.places_df.to_dict("index")

    for u_idx, uid in enumerate(dataset.user_ids):
        u_meta = user_rows[uid]
        u_cuisines = dataset.user_cuisines.get(uid, frozenset())
        u_payments = dataset.user_payments.get(uid, frozenset())
        u_budget = PRICE_LEVEL.get(u_meta["budget"])

        for p_idx, pid in enumerate(dataset.place_ids):
            p_meta = place_rows[pid]
            p_cuisines = dataset.place_cuisines.get(pid, frozenset())
            p_payments = dataset.place_payments.get(pid, frozenset())
            p_parking = dataset.place_parking.get(pid, frozenset())
            p_price = PRICE_LEVEL.get(p_meta["price"])

            d = dist_km[u_idx, p_idx]
            inv_log_dist = 1.0 / (1.0 + np.log1p(d))
            is_nearby = 1.0 if d <= 50.0 else 0.0

            c_jaccard = _jaccard(u_cuisines, p_cuisines)
            c_overlap = float(len(u_cuisines & p_cuisines)) if (u_cuisines and p_cuisines) else 0.0
            pay_match = 1.0 if (u_payments & p_payments) else (0.5 if not p_payments else 0.0)

            if u_budget is None or p_price is None:
                budget_compat = 0.5
                budget_gap = 0.0
            else:
                budget_compat = 1.0 if p_price <= u_budget else 0.0
                budget_gap = u_budget - p_price

            smoke_compat = _is_smoking_compatible(u_meta["smoker"], p_meta["smoking_area"])
            alc_compat = _is_alcohol_compatible(u_meta["drink_level"], p_meta["alcohol"])
            dress_compat = _is_dress_compatible(u_meta["dress_preference"], p_meta["dress_code"])
            amb_compat = _is_ambience_compatible(u_meta["ambience"], p_meta["Rambience"])

            has_parking = bool(p_parking - {"none"})
            if u_meta["transport"] == "car owner":
                parking_car = 1.0 if has_parking else 0.0
            else:
                parking_car = 0.5

            open_wknd = float(p_meta["open_weekend"])

            features[u_idx, p_idx] = (
                inv_log_dist,
                is_nearby,
                c_jaccard,
                c_overlap,
                pay_match,
                budget_compat,
                budget_gap,
                smoke_compat,
                alc_compat,
                dress_compat,
                amb_compat,
                parking_car,
                open_wknd,
            )

    return features, dist_km


def _haversine_single(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_lat1, r_lon1, r_lat2, r_lon2 = np.radians([lat1, lon1, lat2, lon2])
    dlat = r_lat2 - r_lat1
    dlon = r_lon2 - r_lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(r_lat1) * np.cos(r_lat2) * np.sin(dlon / 2.0) ** 2
    return float(2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def compute_single_user_pos_features(
    user: Optional[UserEntity],
    items: Sequence[CatalogItem],
) -> Tuple[np.ndarray, np.ndarray]:
    """Build (n_items, n_pos_features) context matrix and optional distance vector for one user."""
    n_items = len(items)
    feats = np.zeros((n_items, len(POS_FEATURE_NAMES)), dtype=np.float64)
    dists = np.full(n_items, np.nan, dtype=np.float64)

    u_cats = user.preferred_categories if user is not None else frozenset()
    u_tags = user.preferred_tags if user is not None else frozenset()
    u_budget = user.resolved_budget_tier() if user is not None else None
    u_max_price = user.max_price if user is not None else None
    u_has_geo = user is not None and user.latitude is not None and user.longitude is not None

    for idx, item in enumerate(items):
        cat_jac = _jaccard(u_cats, item.categories)
        tag_jac = _jaccard(u_tags, item.tags)

        i_tier = item.resolved_price_tier()
        if u_max_price is not None and item.price is not None:
            budget_compat = 1.0 if item.price <= u_max_price else 0.0
            price_ratio = abs(u_max_price - item.price) / max(u_max_price, 1.0)
            price_aff = float(np.clip(1.0 - price_ratio, 0.0, 1.0))
        elif u_budget is not None and i_tier is not None:
            budget_compat = 1.0 if i_tier <= u_budget else 0.0
            price_aff = 1.0 - abs(u_budget - i_tier) / 2.0
        else:
            budget_compat = 0.5
            price_aff = 0.5

        if u_has_geo and item.latitude is not None and item.longitude is not None:
            d_km = _haversine_single(user.latitude, user.longitude, item.latitude, item.longitude)
            dists[idx] = d_km
            inv_log_dist = 1.0 / (1.0 + np.log1p(d_km))
            is_nearby = 1.0 if d_km <= 50.0 else 0.0
        else:
            inv_log_dist = 0.5
            is_nearby = 1.0

        feats[idx] = (cat_jac, tag_jac, budget_compat, price_aff, inv_log_dist, is_nearby)

    return feats, dists


def build_pos_feature_tensor(
    users: Sequence[UserEntity],
    items: Sequence[CatalogItem],
) -> Tuple[np.ndarray, np.ndarray]:
    """Build (n_users, n_items, n_pos_features) tensor and optional distance matrix."""
    n_users = len(users)
    n_items = len(items)
    tensor = np.zeros((n_users, n_items, len(POS_FEATURE_NAMES)), dtype=np.float64)
    dist_mat = np.full((n_users, n_items), np.nan, dtype=np.float64)

    for u_idx, user in enumerate(users):
        u_feats, u_dists = compute_single_user_pos_features(user, items)
        tensor[u_idx] = u_feats
        dist_mat[u_idx] = u_dists

    return tensor, dist_mat
