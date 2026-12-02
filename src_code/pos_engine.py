"""POS menu & F&B recommendation engine with basket pairing, cold-start, and explainability."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

from src_code.features import POS_FEATURE_NAMES, build_pos_feature_tensor, compute_single_user_pos_features
from src_code.models import _solve_ridge, _solve_user_space_ridge, MaskedALSRecommender
from src_code.schemas import (
    DEFAULT_EVENT_WEIGHTS,
    VALID_MEAL_SLOTS,
    CatalogItem,
    InteractionRecord,
    RecommendationResult,
    UserEntity,
)

_POS_IDX_CAT = POS_FEATURE_NAMES.index("category_jaccard")
_POS_IDX_TAG = POS_FEATURE_NAMES.index("tag_jaccard")
_POS_IDX_BUDGET = POS_FEATURE_NAMES.index("budget_compatible")
_POS_IDX_INV_DIST = POS_FEATURE_NAMES.index("inv_log_dist")


class ItemPairingLeastSquares:
    """Closed-form EASE^R item-to-item Ridge Least Squares for POS cart cross-sell.

    Solves the zero-diagonal constrained Ridge regression across all items simultaneously:
        min_W ||B - B W||_F^2 + reg * ||W||_F^2   subject to diag(W) = 0
    """

    def __init__(self, reg: float = 5.0) -> None:
        self.reg = reg
        self.weights_: Optional[np.ndarray] = None

    def fit(self, basket_matrix: np.ndarray | sparse.spmatrix) -> "ItemPairingLeastSquares":
        """Fit item-to-item pairing matrix from binary (n_baskets, n_items) dense or sparse matrix."""
        n_items = basket_matrix.shape[1]
        if basket_matrix.shape[0] == 0 or n_items == 0:
            self.weights_ = np.zeros((n_items, n_items), dtype=np.float64)
            return self

        if sparse.issparse(basket_matrix):
            gram = (basket_matrix.T @ basket_matrix).toarray().astype(np.float64)
        else:
            gram = np.asarray(basket_matrix.T @ basket_matrix, dtype=np.float64)
        gram[np.diag_indices(n_items)] += self.reg
        inv_gram = np.linalg.inv(gram)
        diag_inv = np.diag(inv_gram)
        safe_diag = np.where(np.abs(diag_inv) < 1e-12, 1.0, diag_inv)

        weights = -inv_gram / safe_diag[None, :]
        np.fill_diagonal(weights, 0.0)
        self.weights_ = np.clip(weights, 0.0, None)
        return self

    def score_cart(self, cart_indices: Sequence[int]) -> np.ndarray:
        """Compute pairing boost vector of shape (n_items,) for current POS cart items."""
        if self.weights_ is None:
            raise RuntimeError("ItemPairingLeastSquares must be fitted before scoring.")
        n_items = self.weights_.shape[0]
        if not cart_indices:
            return np.zeros(n_items, dtype=np.float64)
        scores = np.sum(self.weights_[list(cart_indices)], axis=0)
        return scores / float(len(cart_indices))


class POSMenuRecommender:
    """Unified Least Squares engine for POS food/beverage menus and restaurant catalogs."""

    def __init__(
        self,
        n_factors: int = 8,
        reg_bias: float = 5.0,
        reg_factors: float = 2.0,
        reg_context: float = 25.0,
        reg_implicit: float = 10.0,
        reg_pairing: float = 5.0,
        prior_strength: float = 3.0,
        implicit_weight: float = 3.0,
        pairing_weight: float = 2.5,
        context_weight: float = 0.6,
        meal_slot_weight: float = 0.4,
        n_als_iters: int = 20,
        random_state: int = 42,
    ) -> None:
        self.n_factors = n_factors
        self.reg_bias = reg_bias
        self.reg_factors = reg_factors
        self.reg_context = reg_context
        self.reg_implicit = reg_implicit
        self.reg_pairing = reg_pairing
        self.prior_strength = prior_strength
        self.implicit_weight = implicit_weight
        self.pairing_weight = pairing_weight
        self.context_weight = context_weight
        self.meal_slot_weight = meal_slot_weight
        self.n_als_iters = n_als_iters
        self.random_state = random_state

        # Fitted state
        self.items_: List[CatalogItem] = []
        self.item_id_to_idx_: Dict[str, int] = {}
        self.user_ids_: List[str] = []
        self.user_id_to_idx_: Dict[str, int] = {}
        self.users_by_id_: Dict[str, UserEntity] = {}

        self.global_mean_: float = 1.0
        self.item_prior_: np.ndarray = np.array([], dtype=np.float64)
        self.item_counts_: np.ndarray = np.array([], dtype=np.float64)
        self.user_bias_: np.ndarray = np.array([], dtype=np.float64)
        self.item_bias_: np.ndarray = np.array([], dtype=np.float64)
        self.user_factors_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.item_factors_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.implicit_affinity_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.observed_mask_: np.ndarray = np.empty((0, 0), dtype=bool)

        self.feature_mean_: np.ndarray = np.zeros(len(POS_FEATURE_NAMES), dtype=np.float64)
        self.feature_std_: np.ndarray = np.ones(len(POS_FEATURE_NAMES), dtype=np.float64)
        self.context_weights_: np.ndarray = np.zeros(len(POS_FEATURE_NAMES), dtype=np.float64)

        self.pairing_weights_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.meal_slot_lift_: np.ndarray = np.empty((len(VALID_MEAL_SLOTS), 0), dtype=np.float64)
        self.is_fitted_: bool = False

    def fit(
        self,
        items: Sequence[CatalogItem],
        users: Sequence[UserEntity],
        interactions: Sequence[InteractionRecord],
        event_weights: Optional[Dict[str, float]] = None,
    ) -> "POSMenuRecommender":
        """Train collaborative, contextual, meal-slot, and basket-pairing Least Squares heads."""
        if not items:
            raise ValueError("Cannot fit POSMenuRecommender with an empty item catalog.")

        self.items_ = list(items)
        self.item_id_to_idx_ = {item.item_id: idx for idx, item in enumerate(self.items_)}
        n_items = len(self.items_)

        # Include users referenced in interactions even if missing from user profile table.
        users_map: Dict[str, UserEntity] = {u.user_id: u for u in users}
        for rec in interactions:
            if rec.user_id not in users_map:
                users_map[rec.user_id] = UserEntity(user_id=rec.user_id)

        self.user_ids_ = sorted(users_map.keys())
        self.user_id_to_idx_ = {uid: idx for idx, uid in enumerate(self.user_ids_)}
        self.users_by_id_ = users_map
        ordered_users = [users_map[uid] for uid in self.user_ids_]
        n_users = len(ordered_users)

        # Build explicit score matrix preserving NaN for unobserved pairs.
        score_sums = np.zeros((n_users, n_items), dtype=np.float64)
        score_counts = np.zeros((n_users, n_items), dtype=np.float64)
        baskets_by_key: Dict[str, set[int]] = defaultdict(set)
        slot_counts = np.zeros((len(VALID_MEAL_SLOTS), n_items), dtype=np.float64)
        slot_index = {slot: i for i, slot in enumerate(VALID_MEAL_SLOTS)}

        weights = event_weights or DEFAULT_EVENT_WEIGHTS
        for rec in interactions:
            i_idx = self.item_id_to_idx_.get(rec.item_id)
            u_idx = self.user_id_to_idx_.get(rec.user_id)
            if i_idx is None or u_idx is None:
                continue
            score = rec.resolved_score(weights)
            score_sums[u_idx, i_idx] += score
            score_counts[u_idx, i_idx] += 1.0

            basket_key = f"order:{rec.order_id}" if rec.order_id else f"user:{rec.user_id}"
            baskets_by_key[basket_key].add(i_idx)

            if rec.meal_slot and rec.meal_slot.lower() in slot_index:
                slot_counts[slot_index[rec.meal_slot.lower()], i_idx] += 1.0

        observed_mask = score_counts > 0
        rating_matrix = np.where(observed_mask, score_sums / np.maximum(score_counts, 1.0), np.nan)
        self.observed_mask_ = observed_mask

        # Regularized Bayesian item popularity prior (handles cold-start cleanly).
        if observed_mask.any():
            obs_vals = rating_matrix[observed_mask]
            self.global_mean_ = float(np.mean(obs_vals))
            item_obs_counts = observed_mask.sum(axis=0).astype(np.float64)
            item_obs_sums = np.where(observed_mask, rating_matrix, 0.0).sum(axis=0)
            self.item_counts_ = item_obs_counts
            self.item_prior_ = (
                item_obs_sums + self.prior_strength * self.global_mean_
            ) / (item_obs_counts + self.prior_strength)
        else:
            self.global_mean_ = 1.0
            self.item_counts_ = np.zeros(n_items, dtype=np.float64)
            self.item_prior_ = np.full(n_items, self.global_mean_, dtype=np.float64)

        # Contextual feature tensor & Ridge Least Squares context weights.
        n_feat = len(POS_FEATURE_NAMES)
        if n_users > 0 and observed_mask.any():
            ctx_tensor, _ = build_pos_feature_tensor(ordered_users, self.items_)
            obs_feats = ctx_tensor[observed_mask]
            self.feature_mean_ = obs_feats.mean(axis=0)
            raw_std = obs_feats.std(axis=0)
            self.feature_std_ = np.where(raw_std < 1e-8, 1.0, raw_std)
            feats_std = (ctx_tensor - self.feature_mean_) / self.feature_std_

            # Fit Masked ALS collaborative model on observed entries.
            eff_factors = min(self.n_factors, max(1, min(n_users, n_items) - 1))
            als = MaskedALSRecommender(
                n_factors=eff_factors,
                reg_bias=self.reg_bias,
                reg_factors=self.reg_factors,
                n_iters=self.n_als_iters,
                random_state=self.random_state,
            ).fit(rating_matrix, observed_mask)

            collab_preds = als.predict_collab_matrix()
            residual_y = rating_matrix[observed_mask] - collab_preds[observed_mask]
            reg_diag = np.full(n_feat, self.reg_context, dtype=np.float64)
            self.context_weights_ = _solve_ridge(feats_std[observed_mask], residual_y, reg_diag)

            self.global_mean_ = als.global_mean_
            self.user_bias_ = als.user_bias_.copy()
            self.item_bias_ = als.item_bias_.copy()
            self.user_factors_ = als.user_factors_.copy()
            self.item_factors_ = als.item_factors_.copy()
            self.implicit_affinity_ = _solve_user_space_ridge(
                observed_mask.astype(np.float64), self.reg_implicit
            )
        else:
            self.feature_mean_ = np.zeros(n_feat, dtype=np.float64)
            self.feature_std_ = np.ones(n_feat, dtype=np.float64)
            self.context_weights_ = np.zeros(n_feat, dtype=np.float64)
            self.user_bias_ = np.zeros(n_users, dtype=np.float64)
            self.item_bias_ = np.zeros(n_items, dtype=np.float64)
            self.user_factors_ = np.zeros((n_users, 1), dtype=np.float64)
            self.item_factors_ = np.zeros((n_items, 1), dtype=np.float64)
            self.implicit_affinity_ = np.zeros((n_users, n_items), dtype=np.float64)

        # Fit EASE^R item-to-item basket pairing matrix using sparse CSR storage.
        basket_rows = [sorted(b) for b in baskets_by_key.values() if len(b) >= 2]
        if basket_rows:
            row_idx: List[int] = []
            col_idx: List[int] = []
            for r_idx, item_list in enumerate(basket_rows):
                row_idx.extend([r_idx] * len(item_list))
                col_idx.extend(item_list)
            basket_mat = sparse.csr_matrix(
                (np.ones(len(row_idx), dtype=np.float64), (row_idx, col_idx)),
                shape=(len(basket_rows), n_items),
            )
            pairing_model = ItemPairingLeastSquares(reg=self.reg_pairing).fit(basket_mat)
            self.pairing_weights_ = pairing_model.weights_.copy()
        else:
            self.pairing_weights_ = np.zeros((n_items, n_items), dtype=np.float64)

        # Smoothed meal-slot affinity lift (normalized to [0, 1] per slot).
        self.meal_slot_lift_ = np.zeros((len(VALID_MEAL_SLOTS), n_items), dtype=np.float64)
        total_slot_events = slot_counts.sum(axis=1, keepdims=True)
        for s_idx in range(len(VALID_MEAL_SLOTS)):
            if total_slot_events[s_idx, 0] > 0:
                p_item_slot = (slot_counts[s_idx] + 0.5) / (total_slot_events[s_idx, 0] + 0.5 * n_items)
                max_p = float(np.max(p_item_slot))
                if max_p > 0:
                    self.meal_slot_lift_[s_idx] = p_item_slot / max_p

        self.is_fitted_ = True
        return self

    def _build_reasons(
        self,
        item: CatalogItem,
        user_profile: Optional[UserEntity],
        ctx_vec: np.ndarray,
        dist_km: float,
        cart_indices: Sequence[int],
        pair_score: float,
        meal_slot: Optional[str],
        slot_lift: float,
        item_idx: int,
    ) -> List[str]:
        reasons: List[str] = []

        if cart_indices and pair_score > 0.05:
            best_cart_idx = max(cart_indices, key=lambda ci: float(self.pairing_weights_[ci, item_idx]))
            if self.pairing_weights_[best_cart_idx, item_idx] > 0.05:
                reasons.append(f"Frequently ordered with {self.items_[best_cart_idx].name}")

        if user_profile is not None and ctx_vec[_POS_IDX_CAT] > 0:
            matched = sorted(user_profile.preferred_categories & item.categories)
            if matched:
                reasons.append(f"Matches preferred category: {', '.join(matched[:2])}")

        if user_profile is not None and ctx_vec[_POS_IDX_TAG] > 0:
            matched_tags = sorted(user_profile.preferred_tags & item.tags)
            if matched_tags:
                reasons.append(f"Matches tag: {', '.join(matched_tags[:2])}")

        if user_profile is not None and ctx_vec[_POS_IDX_BUDGET] >= 1.0:
            if user_profile.max_price is not None or user_profile.budget_tier is not None:
                reasons.append("Within customer budget")

        if meal_slot and slot_lift >= 0.65:
            reasons.append(f"Popular during {meal_slot}")

        if not np.isnan(dist_km) and dist_km <= 10.0:
            reasons.append(f"{dist_km:.1f} km from user")

        if not reasons:
            if self.item_counts_[item_idx] >= 3 and self.item_prior_[item_idx] >= self.global_mean_:
                reasons.append("Popular customer favorite")
            else:
                reasons.append("Recommended by Least Squares compatibility score")

        return reasons[:3]

    def recommend(
        self,
        user_id: Optional[str] = None,
        guest_profile: Optional[UserEntity] = None,
        cart_item_ids: Optional[Sequence[str]] = None,
        meal_slot: Optional[str] = None,
        top_n: int = 5,
        price_max: Optional[float] = None,
        required_categories: Optional[Sequence[str]] = None,
        exclude_item_ids: Optional[Sequence[str]] = None,
        max_distance_km: Optional[float] = None,
        exclude_interacted: bool = False,
    ) -> Tuple[List[RecommendationResult], str]:
        """Generate Top-N explainable recommendations for known, cold-start, or walk-in users.

        Returns:
            (recommendations, model_mode) where model_mode is one of
            'personalized_hybrid', 'basket_pairing', or 'cold_start_contextual'.
        """
        if not self.is_fitted_:
            raise RuntimeError("POSMenuRecommender must be fitted or loaded before recommending.")
        if top_n <= 0:
            raise ValueError("top_n must be a positive integer.")

        n_items = len(self.items_)
        u_idx = self.user_id_to_idx_.get(user_id) if user_id else None
        active_profile = guest_profile or (self.users_by_id_.get(user_id) if user_id else None)

        ctx_matrix, dist_vec = compute_single_user_pos_features(active_profile, self.items_)
        ctx_std = (ctx_matrix - self.feature_mean_) / self.feature_std_
        ctx_linear = ctx_std @ self.context_weights_

        # Base rating expectation & collaborative/implicit signal.
        if u_idx is not None and self.observed_mask_.shape[0] > u_idx and self.observed_mask_[u_idx].any():
            collab_pred = (
                self.global_mean_
                + self.user_bias_[u_idx]
                + self.item_bias_
                + (self.user_factors_[u_idx] @ self.item_factors_.T)
            )
            raw_rating = collab_pred + ctx_linear
            implicit_vec = self.implicit_affinity_[u_idx]
            model_mode = "personalized_hybrid"
        else:
            # Cold-start user or anonymous walk-in customer: Bayesian item prior + context.
            raw_rating = self.item_prior_ + 0.5 * ctx_linear
            implicit_vec = np.zeros(n_items, dtype=np.float64)
            model_mode = "cold_start_contextual"

        predicted_rating = np.clip(raw_rating, 0.0, 2.0)

        # POS cart cross-sell pairing signal (EASE^R).
        cart_set = set(cart_item_ids or ())
        cart_indices = [self.item_id_to_idx_[cid] for cid in cart_set if cid in self.item_id_to_idx_]
        if cart_indices and self.pairing_weights_.size > 0:
            pair_scores = np.sum(self.pairing_weights_[cart_indices], axis=0) / float(len(cart_indices))
            if model_mode == "cold_start_contextual":
                model_mode = "basket_pairing"
        else:
            pair_scores = np.zeros(n_items, dtype=np.float64)

        # Meal-slot lift signal.
        slot_clean = meal_slot.lower() if meal_slot else None
        if slot_clean in VALID_MEAL_SLOTS and self.meal_slot_lift_.shape[1] == n_items:
            slot_vec = self.meal_slot_lift_[VALID_MEAL_SLOTS.index(slot_clean)]
        else:
            slot_vec = np.zeros(n_items, dtype=np.float64)

        # Explicit contextual compatibility bonus for ranking (category, tags, budget, optional distance).
        ctx_bonus = (
            0.45 * ctx_matrix[:, _POS_IDX_CAT]
            + 0.25 * ctx_matrix[:, _POS_IDX_TAG]
            + 0.20 * ctx_matrix[:, _POS_IDX_BUDGET]
            + 0.10 * ctx_matrix[:, _POS_IDX_INV_DIST]
        )

        rank_scores = (
            raw_rating
            + self.implicit_weight * implicit_vec
            + self.pairing_weight * pair_scores
            + self.context_weight * ctx_bonus
            + self.meal_slot_weight * slot_vec
        )

        # Build candidate mask: always exclude unavailable items, cart items, and explicit exclusions.
        exclude_set = set(exclude_item_ids or ()) | cart_set
        req_cats = {c.lower() for c in (required_categories or ())}

        candidate_indices: List[int] = []
        for idx, item in enumerate(self.items_):
            if not item.available:
                continue
            if item.item_id in exclude_set:
                continue
            if exclude_interacted and u_idx is not None and self.observed_mask_[u_idx, idx]:
                continue
            if price_max is not None and item.price is not None and item.price > price_max:
                continue
            if req_cats and not (item.categories & req_cats):
                continue
            if max_distance_km is not None and max_distance_km > 0:
                if not np.isnan(dist_vec[idx]) and dist_vec[idx] > max_distance_km:
                    continue
            candidate_indices.append(idx)

        if not candidate_indices:
            return [], model_mode

        cand_arr = np.array(candidate_indices, dtype=int)
        order = cand_arr[np.argsort(rank_scores[cand_arr])[::-1][:top_n]]

        results: List[RecommendationResult] = []
        for rank, idx in enumerate(order, start=1):
            item = self.items_[idx]
            d_val = None if np.isnan(dist_vec[idx]) else round(float(dist_vec[idx]), 2)
            reasons = self._build_reasons(
                item=item,
                user_profile=active_profile,
                ctx_vec=ctx_matrix[idx],
                dist_km=float(dist_vec[idx]),
                cart_indices=cart_indices,
                pair_score=float(pair_scores[idx]),
                meal_slot=slot_clean,
                slot_lift=float(slot_vec[idx]),
                item_idx=int(idx),
            )
            results.append(
                RecommendationResult(
                    rank=rank,
                    item_id=item.item_id,
                    name=item.name,
                    categories=sorted(item.categories),
                    tags=sorted(item.tags),
                    price=item.price,
                    predicted_rating=round(float(predicted_rating[idx]), 4),
                    rank_score=round(float(rank_scores[idx]), 4),
                    distance_km=d_val,
                    reasons=reasons,
                )
            )

        return results, model_mode
