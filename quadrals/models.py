"""Least Squares collaborative and hybrid contextual recommendation models."""

from __future__ import annotations

from typing import Optional

import numpy as np

from quadrals.features import CONTEXT_FEATURE_NAMES

_IDX_INV_DIST = CONTEXT_FEATURE_NAMES.index("inv_log_dist")
_IDX_CUISINE_JACCARD = CONTEXT_FEATURE_NAMES.index("cuisine_jaccard")
_IDX_BUDGET_COMPAT = CONTEXT_FEATURE_NAMES.index("budget_compatible")


def _solve_ridge(design: np.ndarray, target: np.ndarray, reg_diag: np.ndarray) -> np.ndarray:
    """Solve regularized least squares (X^T X + diag(reg)) w = X^T y."""
    gram = design.T @ design + np.diag(reg_diag)
    rhs = design.T @ target
    return np.linalg.solve(gram, rhs)


def _solve_user_space_ridge(matrix: np.ndarray, reg: float) -> np.ndarray:
    """Fit leave-one-out user-space Ridge Least Squares predictions on a dense matrix."""
    n_users, n_places = matrix.shape
    preds = np.zeros((n_users, n_places), dtype=np.float64)
    reg_diag = np.full(max(n_users - 1, 0), reg, dtype=np.float64)

    for u_idx in range(n_users):
        b = matrix[u_idx]
        a_mat = np.delete(matrix, u_idx, axis=0).T
        if a_mat.shape[1] == 0:
            continue
        weights = _solve_ridge(a_mat, b, reg_diag)
        preds[u_idx] = a_mat @ weights

    return preds


class LegacyZeroFilledLeastSquares:
    """Original zero-filled user-space Ridge Least Squares baseline (for ablation)."""

    def __init__(self, reg: float = 0.01) -> None:
        self.reg = reg
        self._predictions: Optional[np.ndarray] = None

    def fit(
        self, rating_matrix: np.ndarray, observed_mask: np.ndarray
    ) -> "LegacyZeroFilledLeastSquares":
        """Fit independent user-space regressions on zero-filled ratings."""
        del observed_mask  # Legacy baseline intentionally ignores missingness mask.
        filled = np.nan_to_num(rating_matrix, nan=0.0)
        self._predictions = _solve_user_space_ridge(filled, self.reg)
        return self

    def predict_matrix(self) -> np.ndarray:
        """Return predicted score matrix of shape (n_users, n_places)."""
        if self._predictions is None:
            raise RuntimeError("Model must be fitted before calling predict_matrix().")
        return self._predictions.copy()


class BiasLeastSquaresRecommender:
    """Exact closed-form Ridge Least Squares bias model: r_ui ~ mu + b_u + b_i."""

    def __init__(self, reg_bias: float = 5.0) -> None:
        self.reg_bias = reg_bias
        self.global_mean_: float = 0.0
        self.user_bias_: Optional[np.ndarray] = None
        self.item_bias_: Optional[np.ndarray] = None

    def fit(
        self, rating_matrix: np.ndarray, observed_mask: np.ndarray
    ) -> "BiasLeastSquaresRecommender":
        """Solve closed-form regularized least squares for global mean and user/item biases."""
        n_users, n_places = rating_matrix.shape
        u_idx, i_idx = np.where(observed_mask)
        y = rating_matrix[u_idx, i_idx]
        self.global_mean_ = float(np.mean(y)) if len(y) else 0.0

        design = np.zeros((len(y), n_users + n_places), dtype=np.float64)
        row_ids = np.arange(len(y))
        design[row_ids, u_idx] = 1.0
        design[row_ids, n_users + i_idx] = 1.0

        reg_diag = np.full(n_users + n_places, self.reg_bias, dtype=np.float64)
        theta = _solve_ridge(design, y - self.global_mean_, reg_diag)

        self.user_bias_ = theta[:n_users]
        self.item_bias_ = theta[n_users:]
        return self

    def predict_matrix(self) -> np.ndarray:
        """Return full (n_users, n_places) predicted rating matrix."""
        if self.user_bias_ is None or self.item_bias_ is None:
            raise RuntimeError("Model must be fitted before calling predict_matrix().")
        return self.global_mean_ + self.user_bias_[:, None] + self.item_bias_[None, :]


class MaskedALSRecommender:
    """Alternating Least Squares (ALS) with user/item biases over observed ratings."""

    def __init__(
        self,
        n_factors: int = 12,
        reg_bias: float = 5.0,
        reg_factors: float = 1.5,
        n_iters: int = 25,
        random_state: int = 42,
    ) -> None:
        self.n_factors = n_factors
        self.reg_bias = reg_bias
        self.reg_factors = reg_factors
        self.n_iters = n_iters
        self.random_state = random_state

        self.global_mean_: float = 0.0
        self.user_bias_: Optional[np.ndarray] = None
        self.item_bias_: Optional[np.ndarray] = None
        self.user_factors_: Optional[np.ndarray] = None
        self.item_factors_: Optional[np.ndarray] = None
        self.train_rmse_history_: list[float] = []

    def _fit_als_loop(
        self,
        rating_matrix: np.ndarray,
        observed_mask: np.ndarray,
        offset_matrix: Optional[np.ndarray] = None,
    ) -> None:
        """Run alternating Ridge Least Squares updates on (rating_matrix - offset_matrix)."""
        n_users, n_places = rating_matrix.shape
        obs_ratings = rating_matrix[observed_mask]
        obs_offset = offset_matrix[observed_mask] if offset_matrix is not None else 0.0
        target_centered = obs_ratings - obs_offset
        self.global_mean_ = float(np.mean(target_centered)) if len(target_centered) else 0.0

        rng = np.random.default_rng(self.random_state)
        self.user_bias_ = np.zeros(n_users, dtype=np.float64)
        self.item_bias_ = np.zeros(n_places, dtype=np.float64)
        self.user_factors_ = rng.normal(0.0, 0.05, size=(n_users, self.n_factors))
        self.item_factors_ = rng.normal(0.0, 0.05, size=(n_places, self.n_factors))
        self.train_rmse_history_ = []

        user_obs_items = [np.where(observed_mask[u])[0] for u in range(n_users)]
        item_obs_users = [np.where(observed_mask[:, i])[0] for i in range(n_places)]
        reg_diag = np.array(
            [self.reg_bias] + [self.reg_factors] * self.n_factors, dtype=np.float64
        )

        effective_ratings = rating_matrix - (offset_matrix if offset_matrix is not None else 0.0)

        for _ in range(self.n_iters):
            # Step A: Fix item parameters, solve exact Ridge Least Squares per user.
            for u, items in enumerate(user_obs_items):
                if len(items) == 0:
                    self.user_bias_[u] = 0.0
                    self.user_factors_[u] = 0.0
                    continue
                q_sub = self.item_factors_[items]
                design_u = np.column_stack([np.ones(len(items)), q_sub])
                target_u = effective_ratings[u, items] - self.global_mean_ - self.item_bias_[items]
                sol_u = _solve_ridge(design_u, target_u, reg_diag)
                self.user_bias_[u] = sol_u[0]
                self.user_factors_[u] = sol_u[1:]

            # Step B: Fix user parameters, solve exact Ridge Least Squares per item.
            for i, users in enumerate(item_obs_users):
                if len(users) == 0:
                    self.item_bias_[i] = 0.0
                    self.item_factors_[i] = 0.0
                    continue
                p_sub = self.user_factors_[users]
                design_i = np.column_stack([np.ones(len(users)), p_sub])
                target_i = effective_ratings[users, i] - self.global_mean_ - self.user_bias_[users]
                sol_i = _solve_ridge(design_i, target_i, reg_diag)
                self.item_bias_[i] = sol_i[0]
                self.item_factors_[i] = sol_i[1:]

            preds = self.predict_collab_matrix()
            err = effective_ratings[observed_mask] - preds[observed_mask]
            self.train_rmse_history_.append(float(np.sqrt(np.mean(err ** 2))))

    def fit(self, rating_matrix: np.ndarray, observed_mask: np.ndarray) -> "MaskedALSRecommender":
        """Fit collaborative ALS model on observed entries only."""
        self._fit_als_loop(rating_matrix, observed_mask, offset_matrix=None)
        return self

    def predict_collab_matrix(self) -> np.ndarray:
        """Return raw collaborative predicted matrix without clipping."""
        if (
            self.user_bias_ is None
            or self.item_bias_ is None
            or self.user_factors_ is None
            or self.item_factors_ is None
        ):
            raise RuntimeError("Model must be fitted before predicting.")
        return (
            self.global_mean_
            + self.user_bias_[:, None]
            + self.item_bias_[None, :]
            + (self.user_factors_ @ self.item_factors_.T)
        )

    def predict_matrix(self, clip_bounds: Optional[tuple[float, float]] = (0.0, 2.0)) -> np.ndarray:
        """Return predicted rating matrix, optionally clipped to valid rating bounds."""
        preds = self.predict_collab_matrix()
        if clip_bounds is not None:
            preds = np.clip(preds, clip_bounds[0], clip_bounds[1])
        return preds


class HybridLeastSquaresRecommender:
    """Dual Explicit + Implicit + Contextual Least Squares recommender.

    Rating prediction head:
        Jointly alternates Ridge regression on contextual compatibility features
        with Masked ALS over observed explicit ratings.
    Ranking head:
        Combines predicted explicit rating with user-space implicit co-visitation
        Ridge Least Squares affinity and contextual proximity/cuisine/budget match.
    """

    def __init__(
        self,
        n_factors: int = 12,
        reg_bias: float = 5.0,
        reg_factors: float = 1.5,
        reg_context: float = 30.0,
        reg_implicit: float = 10.0,
        implicit_weight: float = 6.0,
        context_rank_weight: float = 0.25,
        n_als_iters: int = 20,
        n_outer_iters: int = 3,
        random_state: int = 42,
    ) -> None:
        self.n_factors = n_factors
        self.reg_bias = reg_bias
        self.reg_factors = reg_factors
        self.reg_context = reg_context
        self.reg_implicit = reg_implicit
        self.implicit_weight = implicit_weight
        self.context_rank_weight = context_rank_weight
        self.n_als_iters = n_als_iters
        self.n_outer_iters = n_outer_iters
        self.random_state = random_state

        self.feature_mean_: Optional[np.ndarray] = None
        self.feature_std_: Optional[np.ndarray] = None
        self.context_weights_: Optional[np.ndarray] = None
        self.als_model_: Optional[MaskedALSRecommender] = None
        self._context_term: Optional[np.ndarray] = None
        self._implicit_affinity: Optional[np.ndarray] = None
        self._context_bonus: Optional[np.ndarray] = None

    def fit(
        self,
        rating_matrix: np.ndarray,
        observed_mask: np.ndarray,
        context_features: np.ndarray,
    ) -> "HybridLeastSquaresRecommender":
        """Fit explicit contextual+ALS rating head and implicit visit-affinity head."""
        obs_feats = context_features[observed_mask]
        obs_y = rating_matrix[observed_mask]

        self.feature_mean_ = obs_feats.mean(axis=0)
        raw_std = obs_feats.std(axis=0)
        self.feature_std_ = np.where(raw_std < 1e-8, 1.0, raw_std)

        feats_std = (context_features - self.feature_mean_) / self.feature_std_
        x_obs = feats_std[observed_mask]
        n_features = x_obs.shape[1]

        als = MaskedALSRecommender(
            n_factors=self.n_factors,
            reg_bias=self.reg_bias,
            reg_factors=self.reg_factors,
            n_iters=self.n_als_iters,
            random_state=self.random_state,
        )

        collab_pred = np.full_like(rating_matrix, float(np.mean(obs_y)), dtype=np.float64)
        reg_diag = np.full(n_features, self.reg_context, dtype=np.float64)

        for _ in range(self.n_outer_iters):
            residual_for_ctx = obs_y - collab_pred[observed_mask]
            self.context_weights_ = _solve_ridge(x_obs, residual_for_ctx, reg_diag)
            self._context_term = feats_std @ self.context_weights_

            als._fit_als_loop(rating_matrix, observed_mask, offset_matrix=self._context_term)
            collab_pred = als.predict_collab_matrix()

        self.als_model_ = als

        # Implicit co-visitation Ridge Least Squares over binary visit matrix.
        visit_matrix = observed_mask.astype(np.float64)
        self._implicit_affinity = _solve_user_space_ridge(visit_matrix, self.reg_implicit)

        self._context_bonus = (
            0.6 * context_features[:, :, _IDX_INV_DIST]
            + 0.3 * context_features[:, :, _IDX_CUISINE_JACCARD]
            + 0.1 * context_features[:, :, _IDX_BUDGET_COMPAT]
        )
        return self

    def predict_raw_matrix(self) -> np.ndarray:
        """Return unclipped explicit rating predictions."""
        if self.als_model_ is None or self._context_term is None:
            raise RuntimeError("Model must be fitted before predicting.")
        return self.als_model_.predict_collab_matrix() + self._context_term

    def predict_matrix(self, clip_bounds: Optional[tuple[float, float]] = (0.0, 2.0)) -> np.ndarray:
        """Return predicted explicit rating matrix clipped to [0, 2]."""
        preds = self.predict_raw_matrix()
        if clip_bounds is not None:
            preds = np.clip(preds, clip_bounds[0], clip_bounds[1])
        return preds

    def predict_ranking_matrix(self) -> np.ndarray:
        """Return combined explicit + implicit + context Top-N ranking score matrix."""
        if self._implicit_affinity is None or self._context_bonus is None:
            raise RuntimeError("Model must be fitted before predicting.")
        return (
            self.predict_raw_matrix()
            + self.implicit_weight * self._implicit_affinity
            + self.context_rank_weight * self._context_bonus
        )
