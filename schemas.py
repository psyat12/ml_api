"""
schemas.py - Pydantic models for request validation and response serialisation.

All field constraints are enforced by Pydantic before the request reaches the
route handler, so the handler can assume valid, type-safe data.
"""

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Request schema
# ---------------------------------------------------------------------------

class PredictionRequest(BaseModel):
    """
    Input features required to predict a house price.

    All numeric constraints reflect realistic real-world bounds and are
    validated by Pydantic automatically.
    """

    square_feet: float = Field(
        ...,
        ge=100,
        le=20_000,
        description="Total living area in square feet (100 – 20 000).",
        examples=[1500],
    )
    num_bedrooms: int = Field(
        ...,
        ge=1,
        le=20,
        description="Number of bedrooms (1 – 20).",
        examples=[3],
    )
    num_bathrooms: int = Field(
        ...,
        ge=1,
        le=10,
        description="Number of bathrooms (1 – 10).",
        examples=[2],
    )
    house_age: int = Field(
        ...,
        ge=0,
        le=200,
        description="Age of the house in years (0 – 200).",
        examples=[10],
    )
    distance_to_city: float = Field(
        ...,
        ge=0.0,
        le=500.0,
        description="Distance from the city centre in kilometres (0 – 500).",
        examples=[5.0],
    )
    garage_spaces: int = Field(
        ...,
        ge=0,
        le=10,
        description="Number of garage spaces (0 – 10).",
        examples=[1],
    )
    has_pool: int = Field(
        ...,
        ge=0,
        le=1,
        description="Whether the property has a pool: 1 = yes, 0 = no.",
        examples=[0],
    )

    # ------------------------------------------------------------------
    # Custom validators
    # ------------------------------------------------------------------

    @field_validator("has_pool")
    @classmethod
    def validate_has_pool(cls, v: int) -> int:
        """Ensure has_pool is strictly binary (0 or 1)."""
        if v not in (0, 1):
            raise ValueError("has_pool must be 0 or 1.")
        return v

    @model_validator(mode="after")
    def bathrooms_not_exceed_bedrooms_unreasonably(self) -> "PredictionRequest":
        """Warn (via ValueError) if bathrooms exceed bedrooms by more than 3."""
        if self.num_bathrooms > self.num_bedrooms + 3:
            raise ValueError(
                f"num_bathrooms ({self.num_bathrooms}) seems unreasonably high "
                f"relative to num_bedrooms ({self.num_bedrooms}). "
                "Check your inputs."
            )
        return self

    model_config = {
        "json_schema_extra": {
            "example": {
                "square_feet": 1800,
                "num_bedrooms": 3,
                "num_bathrooms": 2,
                "house_age": 10,
                "distance_to_city": 8.5,
                "garage_spaces": 1,
                "has_pool": 0,
            }
        }
    }


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------

class PredictionResponse(BaseModel):
    """Prediction result returned by POST /predict."""

    predicted_price: float = Field(
        ...,
        description="Predicted house price in USD, rounded to 2 decimal places.",
        examples=[320_000.00],
    )
    currency: str = Field(
        default="USD",
        description="Currency of the predicted price.",
    )
    input_features: dict = Field(
        ...,
        description="Echo of the input features used for this prediction.",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "predicted_price": 320_450.75,
                "currency": "USD",
                "input_features": {
                    "square_feet": 1800,
                    "num_bedrooms": 3,
                    "num_bathrooms": 2,
                    "house_age": 10,
                    "distance_to_city": 8.5,
                    "garage_spaces": 1,
                    "has_pool": 0,
                },
            }
        }
    }


class HealthResponse(BaseModel):
    """Response schema for GET /."""

    status: str = Field(..., examples=["ok"])
    message: str = Field(..., examples=["House Price Prediction API is running."])
    model_loaded: bool = Field(
        ...,
        description="True if the ML model is loaded and ready to serve predictions.",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "status": "ok",
                "message": "House Price Prediction API is running.",
                "model_loaded": True,
            }
        }
    }
