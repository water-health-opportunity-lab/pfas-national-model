#!/usr/bin/env python3
"""Capacity-constrained screening utilities for a three-class ordinal model."""

import numpy as np


N_ORDINAL_CLASSES = 3


def validate_followup_capacity_fraction(capacity_fraction):
    capacity_fraction = float(capacity_fraction)
    if not np.isfinite(capacity_fraction) or not 0.0 <= capacity_fraction <= 1.0:
        raise ValueError("The follow-up capacity fraction must be finite and between 0 and 1.")
    return capacity_fraction


def normalize_ordinal_probabilities(prob):
    prob = np.asarray(prob, dtype=float)
    if prob.ndim != 2 or prob.shape[1] != N_ORDINAL_CLASSES:
        raise ValueError(
            "Expected ordinal probabilities with shape (n_observations, 3)."
        )
    if not np.all(np.isfinite(prob)):
        raise ValueError("Ordinal probabilities must be finite.")
    prob = np.clip(prob, 0.0, None)
    row_sum = prob.sum(axis=1, keepdims=True)
    if np.any(row_sum <= 0.0):
        raise ValueError("Every probability row must have positive total mass.")
    return prob / row_sum


def validate_capacity_temperature(temperature):
    temperature = float(temperature)
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("The capacity temperature must be finite and positive.")
    return temperature


def validate_capacity_optimization_parameters(
    augmented_lagrangian_penalty,
    dual_learning_rate,
    threshold_learning_rate,
):
    augmented_lagrangian_penalty = float(augmented_lagrangian_penalty)
    dual_learning_rate = float(dual_learning_rate)
    threshold_learning_rate = float(threshold_learning_rate)
    if (
        not np.isfinite(augmented_lagrangian_penalty)
        or augmented_lagrangian_penalty < 0.0
    ):
        raise ValueError(
            "The augmented-Lagrangian penalty must be finite and nonnegative."
        )
    if not np.isfinite(dual_learning_rate) or dual_learning_rate <= 0.0:
        raise ValueError("The dual learning rate must be finite and positive.")
    if not np.isfinite(threshold_learning_rate) or threshold_learning_rate <= 0.0:
        raise ValueError(
            "The capacity-threshold learning rate must be finite and positive."
        )
    return (
        augmented_lagrangian_penalty,
        dual_learning_rate,
        threshold_learning_rate,
    )


def validate_screening_cost_matrix(cost_matrix):
    mat = np.asarray(cost_matrix, dtype=float)
    expected_shape = (N_ORDINAL_CLASSES, N_ORDINAL_CLASSES)
    if mat.shape != expected_shape:
        raise ValueError(
            f"Expected a {expected_shape[0]}x{expected_shape[1]} cost matrix."
        )
    if not np.all(np.isfinite(mat)) or np.any(mat < 0.0):
        raise ValueError("The cost matrix must be finite and nonnegative.")
    return mat


def screening_priority_weights_from_cost_matrix(cost_matrix):
    """Return weights for posterior missed-loss avoided by follow-up.

    With confirmatory testing, not flagging has posterior cost
    C[Low,Below] p_Low + C[High,Below] p_High, whereas flagging has
    the same per-well testing cost regardless of the true class. The
    testing cost determines whether follow-up has positive net benefit
    but is constant across wells, so it does not alter their ranking.
    """
    mat = validate_screening_cost_matrix(cost_matrix)
    weights = np.asarray([mat[1, 0], mat[2, 0]], dtype=float)
    if not np.any(weights > 0.0):
        raise ValueError(
            "At least one elevated-to-below cost must be positive for screening."
        )
    return weights


def screening_priority_score(prob, priority_weights=None):
    """Calculate the posterior priority score used to allocate follow-up."""
    prob = normalize_ordinal_probabilities(prob)
    if priority_weights is None:
        priority_weights = np.ones(2, dtype=float)
    priority_weights = np.asarray(priority_weights, dtype=float)
    if priority_weights.shape != (2,):
        raise ValueError("priority_weights must contain one value for Low and High.")
    if not np.all(np.isfinite(priority_weights)) or np.any(priority_weights < 0.0):
        raise ValueError("priority_weights must be finite and nonnegative.")
    if not np.any(priority_weights > 0.0):
        raise ValueError("At least one priority weight must be positive.")
    return prob[:, 1:3] @ priority_weights


def stable_expit(value):
    value = np.asarray(value, dtype=float)
    out = np.empty_like(value, dtype=float)
    nonnegative = value >= 0.0
    out[nonnegative] = 1.0 / (1.0 + np.exp(-value[nonnegative]))
    exp_value = np.exp(value[~nonnegative])
    out[~nonnegative] = exp_value / (1.0 + exp_value)
    return out


def soft_capacity_followup_probability(
    score,
    threshold,
    temperature,
):
    """Smooth approximation to the binary follow-up decision."""
    score = np.asarray(score, dtype=float)
    if not np.all(np.isfinite(score)):
        raise ValueError("Screening priority scores must be finite.")
    threshold = float(threshold)
    if not np.isfinite(threshold):
        raise ValueError("The capacity threshold must be finite.")
    temperature = validate_capacity_temperature(temperature)
    return stable_expit((score - threshold) / temperature)


def initialize_soft_capacity_threshold(score, capacity_fraction, temperature):
    """Find a threshold whose initial mean soft flag rate equals capacity."""
    score = np.asarray(score, dtype=float)
    if score.ndim != 1 or score.size == 0 or not np.all(np.isfinite(score)):
        raise ValueError("score must be a nonempty, finite one-dimensional array.")
    capacity_fraction = validate_followup_capacity_fraction(capacity_fraction)
    temperature = validate_capacity_temperature(temperature)

    if capacity_fraction <= 0.0:
        return float(np.max(score) + 50.0 * temperature)
    if capacity_fraction >= 1.0:
        return float(np.min(score) - 50.0 * temperature)

    lower = float(np.min(score) - 50.0 * temperature)
    upper = float(np.max(score) + 50.0 * temperature)
    for _ in range(100):
        midpoint = 0.5 * (lower + upper)
        mean_flag = float(np.mean(
            soft_capacity_followup_probability(score, midpoint, temperature)
        ))
        if mean_flag > capacity_fraction:
            lower = midpoint
        else:
            upper = midpoint
    return 0.5 * (lower + upper)


def resolve_testing_cost(cost_matrix, testing_cost=None):
    """Validate a per-well confirmatory-testing cost.

    For backward-compatible calls, C[Below,Low] is used as the default
    numerical testing cost.
    """
    mat = validate_screening_cost_matrix(cost_matrix)
    if testing_cost is None:
        testing_cost = float(mat[0, 1])
    testing_cost = float(testing_cost)
    if not np.isfinite(testing_cost) or testing_cost < 0.0:
        raise ValueError("The per-well testing cost must be finite and nonnegative.")
    return testing_cost


def soft_screening_action_loss(
    y_true,
    followup_probability,
    cost_matrix,
    testing_cost=None,
):
    """Per-well expected action loss for a smooth follow-up decision."""
    y_true = np.asarray(y_true, dtype=int)
    followup_probability = np.asarray(followup_probability, dtype=float)
    if y_true.ndim != 1 or followup_probability.shape != y_true.shape:
        raise ValueError(
            "y_true and followup_probability must be same-length vectors."
        )
    if np.any((y_true < 0) | (y_true >= N_ORDINAL_CLASSES)):
        raise ValueError("y_true contains an invalid ordinal class.")
    if (
        not np.all(np.isfinite(followup_probability))
        or np.any(followup_probability < 0.0)
        or np.any(followup_probability > 1.0)
    ):
        raise ValueError("followup_probability must be finite and between 0 and 1.")

    mat = validate_screening_cost_matrix(cost_matrix)
    testing_cost = resolve_testing_cost(mat, testing_cost)
    loss = testing_cost * followup_probability
    loss[y_true == 1] += (
        mat[1, 0] * (1.0 - followup_probability[y_true == 1])
    )
    loss[y_true == 2] += (
        mat[2, 0] * (1.0 - followup_probability[y_true == 2])
    )
    return loss


def soft_screening_action_loss_slope(
    y_true,
    cost_matrix,
    testing_cost=None,
):
    """Derivative of smooth screening action loss with respect to flag probability."""
    y_true = np.asarray(y_true, dtype=int)
    if y_true.ndim != 1:
        raise ValueError("y_true must be one-dimensional.")
    if np.any((y_true < 0) | (y_true >= N_ORDINAL_CLASSES)):
        raise ValueError("y_true contains an invalid ordinal class.")
    mat = validate_screening_cost_matrix(cost_matrix)
    testing_cost = resolve_testing_cost(mat, testing_cost)
    slopes = np.asarray([
        testing_cost,
        testing_cost - mat[1, 0],
        testing_cost - mat[2, 0],
    ])
    return slopes[y_true]


def capacity_augmented_lagrangian(
    mean_statistical_loss,
    mean_soft_flagged_fraction,
    capacity_fraction,
    dual_value,
    augmented_lagrangian_penalty,
):
    """Add an inequality-capacity augmented Lagrangian to a statistical loss."""
    mean_statistical_loss = float(mean_statistical_loss)
    mean_soft_flagged_fraction = float(mean_soft_flagged_fraction)
    capacity_fraction = validate_followup_capacity_fraction(capacity_fraction)
    dual_value = float(dual_value)
    augmented_lagrangian_penalty = float(augmented_lagrangian_penalty)
    if (
        not np.isfinite(mean_statistical_loss)
        or not np.isfinite(mean_soft_flagged_fraction)
        or not np.isfinite(dual_value)
        or dual_value < 0.0
        or not np.isfinite(augmented_lagrangian_penalty)
        or augmented_lagrangian_penalty < 0.0
    ):
        raise ValueError("Invalid augmented-Lagrangian inputs.")
    violation = mean_soft_flagged_fraction - capacity_fraction
    positive_violation = max(0.0, violation)
    return (
        mean_statistical_loss
        + dual_value * violation
        + 0.5 * augmented_lagrangian_penalty * positive_violation ** 2
    )


def capacity_constrained_ordinal_prediction_from_prob(
    prob,
    capacity_fraction,
    priority_weights=None,
    testing_cost=None,
    require_positive_net_benefit=False,
):
    """Flag the highest-priority wells under a hard batch capacity.

    At most floor(B * n) wells are flagged, where B is the capacity fraction.
    A flagged well is assigned Low or High according to which of those two
    fitted probabilities is larger. All remaining wells are assigned Below
    cutoff. By default priority is P(Low)+P(High); supplying Low/High priority
    weights permits cost-weighted allocation. Row index is used only as a
    deterministic tie-breaker.
    """
    prob = normalize_ordinal_probabilities(prob)
    capacity_fraction = validate_followup_capacity_fraction(capacity_fraction)
    n_observations = int(prob.shape[0])
    capacity_count = min(
        n_observations,
        int(np.floor(capacity_fraction * n_observations + 1e-12)),
    )
    followup_score = screening_priority_score(
        prob,
        priority_weights=priority_weights,
    )
    if testing_cost is None:
        testing_cost = 0.0
    testing_cost = float(testing_cost)
    if not np.isfinite(testing_cost) or testing_cost < 0.0:
        raise ValueError("The per-well testing cost must be finite and nonnegative.")
    net_followup_benefit = followup_score - testing_cost
    order = np.lexsort((np.arange(n_observations, dtype=int), -followup_score))
    followup_flag = np.zeros(n_observations, dtype=bool)
    if capacity_count > 0:
        selected_order = order
        if require_positive_net_benefit:
            selected_order = selected_order[
                net_followup_benefit[selected_order] > 0.0
            ]
        followup_flag[selected_order[:capacity_count]] = True

    predicted_class = np.zeros(n_observations, dtype=int)
    if np.any(followup_flag):
        predicted_class[followup_flag] = (
            1 + np.argmax(prob[followup_flag, 1:3], axis=1)
        ).astype(int)

    followup_rank = np.empty(n_observations, dtype=int)
    followup_rank[order] = np.arange(1, n_observations + 1, dtype=int)
    return {
        "predicted_class": predicted_class,
        "followup_flag": followup_flag,
        "followup_score": followup_score,
        "net_followup_benefit": net_followup_benefit,
        "followup_rank": followup_rank,
        "capacity_fraction": capacity_fraction,
        "capacity_count": capacity_count,
        "flagged_count": int(np.sum(followup_flag)),
        "flagged_fraction": (
            float(np.mean(followup_flag)) if n_observations > 0 else np.nan
        ),
        "priority_weights": (
            np.ones(2, dtype=float)
            if priority_weights is None
            else np.asarray(priority_weights, dtype=float).copy()
        ),
        "testing_cost": testing_cost,
        "require_positive_net_benefit": bool(require_positive_net_benefit),
    }


def unconstrained_ordinal_screening_prediction_from_prob(
    prob,
    cost_matrix,
    testing_cost=None,
):
    """Flag every well whose estimated avoided missed-loss exceeds test cost."""
    prob = normalize_ordinal_probabilities(prob)
    mat = validate_screening_cost_matrix(cost_matrix)
    testing_cost = resolve_testing_cost(mat, testing_cost)
    priority_weights = screening_priority_weights_from_cost_matrix(mat)
    followup_score = screening_priority_score(prob, priority_weights)
    net_followup_benefit = followup_score - testing_cost
    followup_flag = net_followup_benefit > 0.0
    predicted_class = np.zeros(prob.shape[0], dtype=int)
    if np.any(followup_flag):
        predicted_class[followup_flag] = (
            1 + np.argmax(prob[followup_flag, 1:3], axis=1)
        ).astype(int)
    order = np.lexsort((np.arange(prob.shape[0], dtype=int), -followup_score))
    followup_rank = np.empty(prob.shape[0], dtype=int)
    followup_rank[order] = np.arange(1, prob.shape[0] + 1, dtype=int)
    return {
        "predicted_class": predicted_class,
        "followup_flag": followup_flag,
        "followup_score": followup_score,
        "net_followup_benefit": net_followup_benefit,
        "followup_rank": followup_rank,
        "testing_cost": testing_cost,
        "flagged_count": int(np.sum(followup_flag)),
        "flagged_fraction": (
            float(np.mean(followup_flag)) if prob.shape[0] > 0 else np.nan
        ),
    }


def capacity_constrained_screening_loss(
    y_true,
    y_pred,
    cost_matrix,
    testing_cost=None,
):
    """Return per-well loss for the binary follow-up action.

    Predicting either Low or High triggers a confirmatory test, whose cost is
    incurred for every flagged well. An elevated well that is not flagged
    additionally incurs its class-specific cost of being assigned Below.
    Once an elevated well is flagged, confirmatory testing resolves its class.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    if y_true.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional.")
    if np.any((y_true < 0) | (y_true >= N_ORDINAL_CLASSES)):
        raise ValueError("y_true contains an invalid ordinal class.")
    if np.any((y_pred < 0) | (y_pred >= N_ORDINAL_CLASSES)):
        raise ValueError("y_pred contains an invalid ordinal class.")

    mat = validate_screening_cost_matrix(cost_matrix)
    testing_cost = resolve_testing_cost(mat, testing_cost)

    followup_flag = y_pred >= 1
    loss = testing_cost * followup_flag.astype(float)
    missed_elevated = (y_true >= 1) & ~followup_flag
    loss[missed_elevated] = mat[y_true[missed_elevated], 0]
    return loss
