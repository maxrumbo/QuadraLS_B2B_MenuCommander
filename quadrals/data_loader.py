"""Data loading and preprocessing for the Least Squares Food Recommender."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "data" / "uci"
SAMPLE_POS_CAFE_PATH = PROJECT_ROOT / "data" / "samples" / "pos_cafe.json"

VALID_RATING_TARGETS = ("food_rating", "rating", "service_rating")

CITY_ALIASES = {
    "s.l.p.": "San Luis Potosi",
    "slp": "San Luis Potosi",
    "san luis potosi": "San Luis Potosi",
    "soledad": "Soledad",
    "cuernavaca": "Cuernavaca",
    "jiutepec": "Jiutepec",
    "victoria": "Ciudad Victoria",
    "cd victoria": "Ciudad Victoria",
    "cd. victoria": "Ciudad Victoria",
    "ciudad victoria": "Ciudad Victoria",
}


def _clean_missing(value: object, default: str = "unknown") -> str:
    """Normalize missing or '?' strings into a canonical label."""
    if pd.isna(value):
        return default
    text = str(value).strip()
    if not text or text == "?":
        return default
    return text


def _normalize_city(value: object) -> str:
    """Normalize restaurant city names while preserving unknown entries."""
    cleaned = _clean_missing(value, default="Unknown")
    if cleaned == "Unknown":
        return cleaned
    lowered = cleaned.lower()
    return CITY_ALIASES.get(lowered, cleaned.title())


def _aggregate_sets(
    df: pd.DataFrame, key_col: str, val_col: str, lowercase: bool = False
) -> Dict[object, FrozenSet[str]]:
    """Group a many-to-many table into a mapping from entity ID to a frozenset."""
    grouped: Dict[object, FrozenSet[str]] = {}
    for key, sub in df.groupby(key_col):
        vals = []
        for raw in sub[val_col].dropna():
            text = str(raw).strip()
            if text and text != "?":
                vals.append(text.lower() if lowercase else text)
        grouped[key] = frozenset(vals)
    return grouped


def _summarize_hours(hours_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize operating days and weekend availability per restaurant."""
    records: List[dict] = []
    for place_id, sub in hours_df.groupby("placeID"):
        days_set = set()
        for raw_days in sub["days"].dropna():
            for day in str(raw_days).split(";"):
                day_clean = day.strip()
                if day_clean:
                    days_set.add(day_clean)
        records.append(
            {
                "placeID": place_id,
                "open_days_count": len(days_set),
                "open_weekend": int(bool({"Sat", "Sun"} & days_set)),
            }
        )
    return pd.DataFrame(records)


@dataclass(frozen=True)
class RestaurantDataset:
    """Container holding ratings, dense/masked matrices, and enriched metadata."""

    ratings: pd.DataFrame
    rating_target: str
    user_ids: List[str]
    place_ids: List[int]
    rating_matrix: np.ndarray  # shape (n_users, n_places), NaN for unrated
    observed_mask: np.ndarray  # boolean mask shape (n_users, n_places)
    users_df: pd.DataFrame  # indexed by userID, aligned with user_ids
    places_df: pd.DataFrame  # indexed by placeID, aligned with place_ids
    user_cuisines: Dict[str, FrozenSet[str]]
    place_cuisines: Dict[int, FrozenSet[str]]
    user_payments: Dict[str, FrozenSet[str]]
    place_payments: Dict[int, FrozenSet[str]]
    place_parking: Dict[int, FrozenSet[str]]


def load_dataset(
    dataset_dir: Optional[Path | str] = None,
    rating_target: str = "food_rating",
) -> RestaurantDataset:
    """Load all 9 CSV files and construct aligned matrices and metadata tables."""
    if rating_target not in VALID_RATING_TARGETS:
        raise ValueError(
            f"rating_target must be one of {VALID_RATING_TARGETS}, got {rating_target!r}"
        )

    base_dir = Path(dataset_dir) if dataset_dir is not None else DEFAULT_DATASET_DIR
    if not base_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {base_dir}")

    ratings = pd.read_csv(base_dir / "rating_final.csv")
    geoplaces = pd.read_csv(base_dir / "geoplaces2.csv")
    chef_cuisine = pd.read_csv(base_dir / "chefmozcuisine.csv")
    chef_accepts = pd.read_csv(base_dir / "chefmozaccepts.csv")
    chef_hours = pd.read_csv(base_dir / "chefmozhours4.csv")
    chef_parking = pd.read_csv(base_dir / "chefmozparking.csv")
    user_profile = pd.read_csv(base_dir / "userprofile.csv")
    user_cuisine = pd.read_csv(base_dir / "usercuisine.csv")
    user_payment = pd.read_csv(base_dir / "userpayment.csv")

    # Preserve NaN for unrated (user, place) pairs so explicit 0 ratings stay distinct.
    pivot = ratings.pivot_table(
        index="userID",
        columns="placeID",
        values=rating_target,
        aggfunc="mean",
    )
    user_ids = pivot.index.tolist()
    place_ids = [int(pid) for pid in pivot.columns.tolist()]
    rating_matrix = pivot.to_numpy(dtype=np.float64)
    observed_mask = ~np.isnan(rating_matrix)

    # Enrich restaurant table aligned to place_ids.
    hours_summary = _summarize_hours(chef_hours)
    places = geoplaces.merge(hours_summary, on="placeID", how="left")
    places["open_days_count"] = places["open_days_count"].fillna(0).astype(int)
    places["open_weekend"] = places["open_weekend"].fillna(0).astype(int)
    places["city_clean"] = places["city"].apply(_normalize_city)
    places["name_clean"] = places["name"].apply(lambda v: _clean_missing(v, "Unknown"))
    for col in ("price", "alcohol", "smoking_area", "dress_code", "Rambience", "accessibility"):
        places[col] = places[col].apply(lambda v: _clean_missing(v, "unknown").lower())

    place_cuisines = _aggregate_sets(chef_cuisine, "placeID", "Rcuisine", lowercase=False)
    place_payments = _aggregate_sets(chef_accepts, "placeID", "Rpayment", lowercase=True)
    place_parking = _aggregate_sets(chef_parking, "placeID", "parking_lot", lowercase=True)

    places["cuisine_list"] = places["placeID"].apply(
        lambda pid: ", ".join(sorted(place_cuisines.get(pid, ()))) or "Not listed"
    )
    places = places.set_index("placeID").reindex(place_ids)

    # Enrich user table aligned to user_ids.
    users = user_profile.copy()
    for col in ("smoker", "drink_level", "dress_preference", "ambience", "transport", "budget"):
        users[col] = users[col].apply(lambda v: _clean_missing(v, "unknown").lower())
    users = users.set_index("userID").reindex(user_ids)

    user_cuisines = _aggregate_sets(user_cuisine, "userID", "Rcuisine", lowercase=False)
    user_payments = _aggregate_sets(user_payment, "userID", "Upayment", lowercase=True)

    return RestaurantDataset(
        ratings=ratings,
        rating_target=rating_target,
        user_ids=user_ids,
        place_ids=place_ids,
        rating_matrix=rating_matrix,
        observed_mask=observed_mask,
        users_df=users,
        places_df=places,
        user_cuisines=user_cuisines,
        place_cuisines=place_cuisines,
        user_payments=user_payments,
        place_payments=place_payments,
        place_parking=place_parking,
    )
