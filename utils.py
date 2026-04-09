"""
utils.py - Data preprocessing utilities for inference.

This module bridges the Pydantic request schema and the numpy array that the
scikit-learn pipeline expects.  Keeping preprocessing logic here (rather than
inside the route handler) makes it easy to unit-test independently.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

# NOTE: import only the TYPE to avoid a circular dependency at runtime.
if TYPE_CHECKING:
    from schemas import PredictionRequest

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature order MUST match the order used during training (see model.py)
# ---------------------------------------------------------------------------
FEATURE_ORDER = [
    "square_feet",
    "num_bedrooms",
    "num_bathrooms",
    "house_age",
    "distance_to_city",
    "garage_spaces",
    "has_pool",
]


def preprocess_input(request: "PredictionRequest") -> np.ndarray:
    """
    Convert a validated PredictionRequest into a 2-D numpy array suitable
    for scikit-learn's predict() method.

    Parameters
    ----------
    request : PredictionRequest
        A fully validated Pydantic model instance.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame with named columns matching training features.

    Raises
    ------
    ValueError
        If any expected feature is missing from the request object.
    """
    try:
        # Build a dict in the exact feature order the model was trained on
        feature_dict = {
            feature: float(getattr(request, feature)) for feature in FEATURE_ORDER
        }
    except AttributeError as exc:
        missing_field = str(exc).split("'")[-2]
        raise ValueError(
            f"Required feature '{missing_field}' is missing from the request."
        ) from exc

    # Return a single-row DataFrame so sklearn receives named columns,
    # which avoids UserWarning about feature names during inference.
    feature_df = pd.DataFrame([feature_dict])

    logger.debug(
        "Preprocessed features: %s → shape %s",
        feature_dict,
        feature_df.shape,
    )

    return feature_df


def validate_feature_ranges(request: "PredictionRequest") -> list[str]:
    """
    Run optional domain-level sanity checks beyond Pydantic's field
    constraints.  Returns a list of human-readable warning strings; an
    empty list means all checks passed.

    These checks do NOT raise exceptions – they are informational only.
    The caller can choose to log or surface them.

    Parameters
    ----------
    request : PredictionRequest

    Returns
    -------
    list[str]
        Warning messages (empty if no issues found).
    """
    warnings: list[str] = []

    # Unusually large property
    if request.square_feet > 10_000:
        warnings.append(
            f"square_feet={request.square_feet} is unusually large; "
            "the model was trained on properties up to 5 000 sq ft."
        )

    # Very old property
    if request.house_age > 100:
        warnings.append(
            f"house_age={request.house_age} exceeds the training range (0–50 yrs); "
            "prediction accuracy may be reduced."
        )

    # Very remote property
    if request.distance_to_city > 100:
        warnings.append(
            f"distance_to_city={request.distance_to_city} km is far outside "
            "the training range (0.5–50 km)."
        )

    for msg in warnings:
        logger.warning("Input validation warning: %s", msg)

    return warnings
