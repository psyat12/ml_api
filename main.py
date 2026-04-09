"""
main.py - FastAPI application entry point.

Run with:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from model import load_model
from schemas import PredictionRequest, PredictionResponse, HealthResponse
from utils import preprocess_input

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application state – holds the trained model so it is loaded only once
# ---------------------------------------------------------------------------
app_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the ML model when the server starts; release on shutdown."""
    logger.info("Loading trained model …")
    app_state["model"] = load_model()
    logger.info("Model loaded successfully.")
    yield
    app_state.clear()
    logger.info("Application shutdown – resources released.")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="House Price Prediction API",
    description=(
        "A production-ready REST API that serves a scikit-learn regression "
        "model trained to predict house prices from structural features."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """
    Health-check endpoint.

    Returns a simple status message confirming the API is running and
    whether the ML model is loaded and ready to serve predictions.
    """
    model_ready = "model" in app_state and app_state["model"] is not None
    return HealthResponse(
        status="ok",
        message="House Price Prediction API is running.",
        model_loaded=model_ready,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(payload: PredictionRequest) -> PredictionResponse:
    """
    Predict house price from input features.

    Accepts a JSON body with house attributes, preprocesses them, runs
    inference with the loaded regression model, and returns the predicted
    price together with the feature values that were used.

    Raises:
        HTTPException 503: If the model has not been loaded yet.
        HTTPException 422: Pydantic validation errors (automatic).
        HTTPException 500: Unexpected inference errors.
    """
    # Guard: ensure model is available
    if "model" not in app_state or app_state["model"] is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Please train the model first.",
        )

    try:
        # Step 1: convert Pydantic model → numpy array
        feature_array = preprocess_input(payload)

        # Step 2: run inference
        model = app_state["model"]
        raw_prediction: float = float(model.predict(feature_array)[0])

        # Step 3: clamp to a sensible floor (prices cannot be negative)
        predicted_price = max(raw_prediction, 0.0)

        logger.info(
            "Prediction | input=%s | predicted_price=%.2f",
            payload.model_dump(),
            predicted_price,
        )

        return PredictionResponse(
            predicted_price=round(predicted_price, 2),
            currency="USD",
            input_features=payload.model_dump(),
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error during prediction: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(exc)}",
        ) from exc


# ---------------------------------------------------------------------------
# Custom exception handler – returns JSON instead of plain text for 422s
# ---------------------------------------------------------------------------
@app.exception_handler(422)
async def validation_exception_handler(request, exc):
    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors(), "body": exc.body},  # type: ignore[attr-defined]
    )
