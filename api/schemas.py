"""Pydantic v2 request and response DTOs for the B2B POS Recommendation API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class TenantCreateRequest(BaseModel):
    tenant_id: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    name: str = Field(..., min_length=2, max_length=160)
    plan: Literal["free", "starter", "growth"] = "starter"
    rate_limit_per_min: int = Field(default=120, ge=1, le=10000)


class TenantCreateResponse(BaseModel):
    tenant_id: str
    name: str
    plan: str
    key_id: str
    key_prefix: str
    api_key: str  # Shown once on creation; stored hashed in PostgreSQL.


class ApiKeyCreateRequest(BaseModel):
    label: str = Field(default="default", max_length=100)


class ApiKeyCreateResponse(BaseModel):
    key_id: str
    tenant_id: str
    key_prefix: str
    api_key: str
    label: str


class CatalogItemIn(BaseModel):
    item_id: str = Field(..., min_length=1, max_length=128)
    name: str = Field(..., min_length=1, max_length=200)
    categories: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    price: Optional[float] = Field(default=None, ge=0.0)
    price_tier: Optional[int] = Field(default=None, ge=0, le=2)
    available: bool = True
    latitude: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    attributes: Dict[str, str] = Field(default_factory=dict)


class ItemsUpsertRequest(BaseModel):
    items: List[CatalogItemIn] = Field(..., min_length=1, max_length=1000)


class UserProfileIn(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    budget_tier: Optional[int] = Field(default=None, ge=0, le=2)
    max_price: Optional[float] = Field(default=None, ge=0.0)
    preferred_categories: List[str] = Field(default_factory=list)
    preferred_tags: List[str] = Field(default_factory=list)
    latitude: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    attributes: Dict[str, str] = Field(default_factory=dict)


class UsersUpsertRequest(BaseModel):
    users: List[UserProfileIn] = Field(..., min_length=1, max_length=1000)


class InteractionIn(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    item_id: str = Field(..., min_length=1, max_length=128)
    event_type: Literal["view", "click", "add_to_cart", "order", "rating"] = "order"
    value: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    order_id: Optional[str] = Field(default=None, max_length=128)
    meal_slot: Optional[Literal["morning", "lunch", "afternoon", "dinner"]] = None


class InteractionsBatchRequest(BaseModel):
    interactions: List[InteractionIn] = Field(..., min_length=1, max_length=5000)


class BatchAckResponse(BaseModel):
    tenant_id: str
    processed: int


class GuestProfileIn(BaseModel):
    budget_tier: Optional[int] = Field(default=None, ge=0, le=2)
    max_price: Optional[float] = Field(default=None, ge=0.0)
    preferred_categories: List[str] = Field(default_factory=list)
    preferred_tags: List[str] = Field(default_factory=list)
    latitude: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(default=None, ge=-180.0, le=180.0)


class RecommendRequest(BaseModel):
    user_id: Optional[str] = None
    guest_profile: Optional[GuestProfileIn] = None
    cart_item_ids: List[str] = Field(default_factory=list)
    meal_slot: Optional[Literal["morning", "lunch", "afternoon", "dinner"]] = None
    top_n: int = Field(default=5, ge=1, le=50)
    price_max: Optional[float] = Field(default=None, ge=0.0)
    required_categories: List[str] = Field(default_factory=list)
    exclude_item_ids: List[str] = Field(default_factory=list)
    max_distance_km: Optional[float] = Field(default=None, gt=0.0)
    exclude_interacted: bool = False


class RecommendedItemOut(BaseModel):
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


class RecommendResponse(BaseModel):
    recommendation_id: str
    tenant_id: str
    model_mode: str
    model_run_id: Optional[str]
    latency_ms: float
    cached: bool = False
    recommendations: List[RecommendedItemOut]


class FeedbackRequest(BaseModel):
    recommendation_id: str = Field(..., min_length=1, max_length=64)
    item_id: str = Field(..., min_length=1, max_length=128)
    action: Literal["impression", "click", "add_to_cart", "order", "dismiss"]
    user_id: Optional[str] = Field(default=None, max_length=128)
    sync_to_interactions: bool = Field(
        default=True,
        description="Automatically record click/add_to_cart/order feedback as training interactions.",
    )


class FeedbackResponse(BaseModel):
    status: str
    recommendation_id: str
    item_id: str
    action: str
    synced_interactions: int = 0


class ModelRunResponse(BaseModel):
    run_id: str
    tenant_id: str
    status: str
    metrics: Dict[str, Any] = Field(default_factory=dict)
    error_message: Optional[str] = None
    created_at: datetime
    completed_at: Optional[datetime] = None


class AnalyticsSummaryResponse(BaseModel):
    tenant_id: str
    total_recommendations: int
    impressions: int
    clicks: int
    add_to_carts: int
    orders: int
    ctr: float
    conversion_rate: float
    p95_latency_ms: float
    active_run_id: Optional[str]


class HealthResponse(BaseModel):
    status: str
    database: str
    cache_backend: str
    loaded_tenants: int
