"""Domain-agnostic schemas for POS food/beverage menu and restaurant recommendation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple

VALID_MEAL_SLOTS: Tuple[str, ...] = ("morning", "lunch", "afternoon", "dinner")

DEFAULT_EVENT_WEIGHTS: Dict[str, float] = {
    "view": 0.4,
    "click": 0.8,
    "add_to_cart": 1.3,
    "order": 2.0,
    "rating": 1.0,  # Explicit ratings use their numeric value directly.
}


def infer_price_tier(
    price: Optional[float],
    low_threshold: float = 30000.0,
    high_threshold: float = 65000.0,
) -> Optional[int]:
    """Map a numeric menu price into an ordinal tier (0=low, 1=medium, 2=high)."""
    if price is None:
        return None
    if price <= low_threshold:
        return 0
    if price <= high_threshold:
        return 1
    return 2


@dataclass(frozen=True)
class CatalogItem:
    """Generic menu item or restaurant entry."""

    item_id: str
    name: str
    categories: FrozenSet[str] = field(default_factory=frozenset)
    tags: FrozenSet[str] = field(default_factory=frozenset)
    price: Optional[float] = None
    price_tier: Optional[int] = None
    available: bool = True
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    attributes: Dict[str, str] = field(default_factory=dict)

    def resolved_price_tier(self) -> Optional[int]:
        """Return explicit price_tier or infer one from numeric price."""
        if self.price_tier is not None:
            return self.price_tier
        return infer_price_tier(self.price)


@dataclass(frozen=True)
class UserEntity:
    """Generic customer profile (member or inline walk-in/guest preference)."""

    user_id: str
    budget_tier: Optional[int] = None
    max_price: Optional[float] = None
    preferred_categories: FrozenSet[str] = field(default_factory=frozenset)
    preferred_tags: FrozenSet[str] = field(default_factory=frozenset)
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    attributes: Dict[str, str] = field(default_factory=dict)

    def resolved_budget_tier(self) -> Optional[int]:
        """Return explicit budget_tier or infer one from numeric max_price."""
        if self.budget_tier is not None:
            return self.budget_tier
        return infer_price_tier(self.max_price)


@dataclass(frozen=True)
class InteractionRecord:
    """Single user-item interaction or POS transaction line item."""

    user_id: str
    item_id: str
    event_type: str = "order"
    value: Optional[float] = None
    order_id: Optional[str] = None
    meal_slot: Optional[str] = None
    timestamp: Optional[str] = None

    def resolved_score(
        self, event_weights: Optional[Dict[str, float]] = None
    ) -> float:
        """Resolve an interaction into a bounded explicit-scale score in [0.0, 2.0]."""
        weights = event_weights or DEFAULT_EVENT_WEIGHTS
        if self.event_type == "rating" and self.value is not None:
            return float(max(0.0, min(2.0, self.value)))
        if self.value is not None:
            return float(max(0.0, min(2.0, self.value)))
        return float(weights.get(self.event_type, 1.0))


@dataclass(frozen=True)
class RecommendationResult:
    """Explainable recommendation entry produced by the POS menu engine."""

    rank: int
    item_id: str
    name: str
    categories: List[str]
    tags: List[str]
    price: Optional[float]
    predicted_rating: float
    rank_score: float
    distance_km: Optional[float]
    reasons: List[str]
