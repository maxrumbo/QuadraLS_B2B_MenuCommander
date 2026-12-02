"""Contextual feature extraction for (user, restaurant) pairs."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from src_code.data_loader import RestaurantDataset

EARTH_RADIUS_KM = 6371.0
PRICE_LEVEL = {"low": 0.0, "medium": 1.0, "high": 2.0}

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
