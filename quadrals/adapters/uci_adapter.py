"""Adapter converting the 9-file UCI Restaurant dataset into generic schemas."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from quadrals.data_loader import DEFAULT_DATASET_DIR, load_dataset
from quadrals.features import PRICE_LEVEL
from quadrals.schemas import CatalogItem, InteractionRecord, UserEntity


def load_uci_as_generic(
    dataset_dir: Optional[Path | str] = None,
    rating_target: str = "food_rating",
) -> Tuple[List[CatalogItem], List[UserEntity], List[InteractionRecord]]:
    """Load the UCI dataset via data_loader and map it into generic POS/F&B entities."""
    ds = load_dataset(dataset_dir or DEFAULT_DATASET_DIR, rating_target=rating_target)

    items: List[CatalogItem] = []
    for pid in ds.place_ids:
        row = ds.places_df.loc[pid]
        p_tier = PRICE_LEVEL.get(row["price"])
        cuisines = frozenset(c.lower() for c in ds.place_cuisines.get(pid, frozenset()))
        payments = ds.place_payments.get(pid, frozenset())
        parking = ds.place_parking.get(pid, frozenset())
        items.append(
            CatalogItem(
                item_id=str(pid),
                name=str(row["name_clean"]),
                categories=cuisines,
                tags=frozenset(
                    t
                    for t in (
                        row["Rambience"],
                        row["dress_code"],
                        "weekend_open" if row["open_weekend"] else "",
                    )
                    if t and t != "unknown"
                ),
                price=None,
                price_tier=int(p_tier) if p_tier is not None else None,
                available=True,
                latitude=float(row["latitude"]),
                longitude=float(row["longitude"]),
                attributes={
                    "city": str(row["city_clean"]),
                    "alcohol": str(row["alcohol"]),
                    "smoking_area": str(row["smoking_area"]),
                    "payments": ",".join(sorted(payments)),
                    "parking": ",".join(sorted(parking)),
                },
            )
        )

    users: List[UserEntity] = []
    for uid in ds.user_ids:
        row = ds.users_df.loc[uid]
        b_tier = PRICE_LEVEL.get(row["budget"])
        u_cuisines = frozenset(c.lower() for c in ds.user_cuisines.get(uid, frozenset()))
        u_payments = ds.user_payments.get(uid, frozenset())
        users.append(
            UserEntity(
                user_id=str(uid),
                budget_tier=int(b_tier) if b_tier is not None else None,
                max_price=None,
                preferred_categories=u_cuisines,
                preferred_tags=frozenset(
                    t
                    for t in (row["ambience"], row["dress_preference"])
                    if t and t not in {"unknown", "no preference"}
                ),
                latitude=float(row["latitude"]),
                longitude=float(row["longitude"]),
                attributes={
                    "smoker": str(row["smoker"]),
                    "drink_level": str(row["drink_level"]),
                    "transport": str(row["transport"]),
                    "payments": ",".join(sorted(u_payments)),
                },
            )
        )

    interactions: List[InteractionRecord] = []
    for row in ds.ratings.itertuples(index=False):
        score = float(getattr(row, rating_target))
        interactions.append(
            InteractionRecord(
                user_id=str(row.userID),
                item_id=str(int(row.placeID)),
                event_type="rating",
                value=score,
                order_id=None,
                meal_slot=None,
            )
        )

    return items, users, interactions
