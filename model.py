"""
model.py - ML model training, persistence, and loading.

Responsibilities
----------------
* Generate (or load) a synthetic house-price dataset.
* Train a gradient-boosted regression model with scikit-learn.
* Print performance metrics after training.
* Persist the trained model to disk with joblib.
* Expose a load_model() helper for the FastAPI application.

Run this module directly to (re)train the model:
    python model.py
"""

import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
SAVED_MODEL_DIR = BASE_DIR / "saved_model"
MODEL_PATH = SAVED_MODEL_DIR / "house_price_model.pkl"

# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------

def generate_dataset(n_samples: int = 2_000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic house-price dataset.

    Features
    --------
    square_feet     : Total living area (500 – 5000 sq ft)
    num_bedrooms    : Number of bedrooms (1 – 6)
    num_bathrooms   : Number of bathrooms (1 – 4)
    house_age       : Age of the house in years (0 – 50)
    distance_to_city: Distance to city centre in km (0.5 – 50)
    garage_spaces   : Number of garage spaces (0 – 3)
    has_pool        : Binary flag – 1 if pool present

    Target
    ------
    price           : House price in USD (derived formula + Gaussian noise)
    """
    rng = np.random.default_rng(random_state)

    square_feet = rng.integers(500, 5_001, n_samples).astype(float)
    num_bedrooms = rng.integers(1, 7, n_samples).astype(float)
    num_bathrooms = rng.integers(1, 5, n_samples).astype(float)
    house_age = rng.integers(0, 51, n_samples).astype(float)
    distance_to_city = rng.uniform(0.5, 50.0, n_samples)
    garage_spaces = rng.integers(0, 4, n_samples).astype(float)
    has_pool = rng.integers(0, 2, n_samples).astype(float)

    # Deterministic price formula (domain-informed weights)
    price = (
        100 * square_feet
        + 15_000 * num_bedrooms
        + 20_000 * num_bathrooms
        - 2_000 * house_age
        - 3_000 * distance_to_city
        + 10_000 * garage_spaces
        + 25_000 * has_pool
        + 50_000  # base price
    )

    # Add realistic Gaussian noise (~10 % of mean price)
    noise = rng.normal(0, 30_000, n_samples)
    price = np.maximum(price + noise, 50_000)  # floor at $50 k

    return pd.DataFrame(
        {
            "square_feet": square_feet,
            "num_bedrooms": num_bedrooms,
            "num_bathrooms": num_bathrooms,
            "house_age": house_age,
            "distance_to_city": distance_to_city,
            "garage_spaces": garage_spaces,
            "has_pool": has_pool,
            "price": price,
        }
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

FEATURE_COLUMNS = [
    "square_feet",
    "num_bedrooms",
    "num_bathrooms",
    "house_age",
    "distance_to_city",
    "garage_spaces",
    "has_pool",
]
TARGET_COLUMN = "price"


def train_model() -> Pipeline:
    """
    Train a GradientBoostingRegressor pipeline and save it to disk.

    Returns
    -------
    Pipeline
        Fitted sklearn Pipeline (StandardScaler → GradientBoostingRegressor).
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    logger.info("Generating synthetic dataset …")
    df = generate_dataset()

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    logger.info("Train samples: %d | Test samples: %d", len(X_train), len(X_test))

    # Pipeline: feature scaling + gradient boosting
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "regressor",
                GradientBoostingRegressor(
                    n_estimators=200,
                    learning_rate=0.1,
                    max_depth=4,
                    random_state=42,
                ),
            ),
        ]
    )

    logger.info("Training model …")
    pipeline.fit(X_train, y_train)

    # ------------------------------------------------------------------
    # Performance metrics
    # ------------------------------------------------------------------
    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred)

    print("\n" + "=" * 50)
    print("       MODEL PERFORMANCE METRICS (Test Set)")
    print("=" * 50)
    print(f"  Mean Absolute Error  (MAE) : ${mae:>12,.2f}")
    print(f"  Root Mean Sq. Error (RMSE) : ${rmse:>12,.2f}")
    print(f"  R² Score                   : {r2:>14.4f}")
    print("=" * 50 + "\n")

    # ------------------------------------------------------------------
    # Persist to disk
    # ------------------------------------------------------------------
    SAVED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    logger.info("Model saved to %s", MODEL_PATH)

    return pipeline


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_model() -> Pipeline:
    """
    Load the trained model from disk.

    If the model file does not exist, trains a new model first.

    Returns
    -------
    Pipeline
        Fitted sklearn Pipeline ready for inference.

    Raises
    ------
    RuntimeError
        If the model cannot be loaded after an attempted training run.
    """
    if not MODEL_PATH.exists():
        logger.warning(
            "No saved model found at %s – training a new one …", MODEL_PATH
        )
        return train_model()

    logger.info("Loading model from %s", MODEL_PATH)
    model = joblib.load(MODEL_PATH)
    logger.info("Model loaded successfully.")
    return model


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    train_model()
