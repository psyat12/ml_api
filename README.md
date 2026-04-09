# 🏠 House Price Prediction API

A production-ready REST API built with **FastAPI** and **scikit-learn** that
predicts house prices from structural property features.

---

## Project Structure

```
ml_api/
├── main.py              # FastAPI application & route handlers
├── model.py             # Dataset generation, model training & persistence
├── schemas.py           # Pydantic request / response models
├── utils.py             # Preprocessing helpers (request → numpy array)
├── requirements.txt     # Pinned dependencies
├── saved_model/
│   └── house_price_model.pkl   # Generated after training
└── README.md
```

---

## Quickstart

### 1 – Create and activate a virtual environment

**Windows (Command Prompt or PowerShell):**
```bat
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

> Once the venv is active your prompt will show `(.venv)`.
> All `python` and `pip` commands below run inside that environment.

### 2 – Install dependencies

```bat
pip install -r requirements.txt
```

### 3 – Train the model  *(generates `saved_model/house_price_model.pkl`)*

```bat
python model.py
```

Expected output:
```
==================================================
       MODEL PERFORMANCE METRICS (Test Set)
==================================================
  Mean Absolute Error  (MAE) :   $25,889.22
  Root Mean Sq. Error (RMSE) :   $32,676.83
  R² Score                   :       0.9523
==================================================
```

### 4 – Start the API server

```bat
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

> The `--reload` flag watches for file changes and is intended for
> development only.  Remove it in production.

The API is now available at **http://localhost:8000**.

---

## API Endpoints

| Method | Path       | Description                        |
|--------|------------|------------------------------------|
| GET    | `/`        | Health check – is the API running? |
| POST   | `/predict` | Predict house price from features  |
| GET    | `/docs`    | Interactive Swagger UI             |
| GET    | `/redoc`   | ReDoc documentation                |

---

## Example Requests

### Health check

```bash
curl http://localhost:8000/
```

```json
{
  "status": "ok",
  "message": "House Price Prediction API is running.",
  "model_loaded": true
}
```

---

### Predict house price

```bash
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{
           "square_feet": 1800,
           "num_bedrooms": 3,
           "num_bathrooms": 2,
           "house_age": 10,
           "distance_to_city": 8.5,
           "garage_spaces": 1,
           "has_pool": 0
         }'
```

```json
{
  "predicted_price": 324180.45,
  "currency": "USD",
  "input_features": {
    "square_feet": 1800,
    "num_bedrooms": 3,
    "num_bathrooms": 2,
    "house_age": 10,
    "distance_to_city": 8.5,
    "garage_spaces": 1,
    "has_pool": 0
  }
}
```

---

### Luxury property with pool

```bash
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{
           "square_feet": 4200,
           "num_bedrooms": 5,
           "num_bathrooms": 4,
           "house_age": 2,
           "distance_to_city": 3.0,
           "garage_spaces": 3,
           "has_pool": 1
         }'
```

---

### Validation error (invalid input)

```bash
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"square_feet": -50, "num_bedrooms": 3}'
```

```json
{
  "detail": [
    {
      "type": "greater_than_equal",
      "loc": ["body", "square_feet"],
      "msg": "Input should be greater than or equal to 100",
      "input": -50
    }
  ]
}
```

---

## Input Feature Reference

| Field              | Type  | Range        | Description                         |
|--------------------|-------|--------------|-------------------------------------|
| `square_feet`      | float | 100 – 20 000 | Total living area (sq ft)           |
| `num_bedrooms`     | int   | 1 – 20       | Number of bedrooms                  |
| `num_bathrooms`    | int   | 1 – 10       | Number of bathrooms                 |
| `house_age`        | int   | 0 – 200      | Age of the house (years)            |
| `distance_to_city` | float | 0 – 500      | Distance to city centre (km)        |
| `garage_spaces`    | int   | 0 – 10       | Number of garage spaces             |
| `has_pool`         | int   | 0 or 1       | Pool present? (1 = yes, 0 = no)     |

---

## Architecture Notes

```
Request (JSON)
     │
     ▼
PredictionRequest (Pydantic validation)   ← schemas.py
     │
     ▼
preprocess_input()                         ← utils.py
     │  (converts to numpy array)
     ▼
Pipeline.predict()                         ← model loaded at startup
     │  (StandardScaler → GradientBoostingRegressor)
     ▼
PredictionResponse (JSON)                  ← schemas.py
```

**Key design decisions:**

- The model is loaded **once at startup** via FastAPI's `lifespan` context
  manager and stored in `app_state` — no disk I/O per request.
- Training and inference are cleanly separated: `model.py` owns training,
  `utils.py` owns feature engineering for inference.
- All input validation is handled declaratively in `schemas.py` via Pydantic
  field constraints, keeping route handlers clean.
- Prediction results are logged at INFO level for auditing.

---

## Running Tests

```bat
pytest -v
```

---

## Production Deployment Tips

**Linux / macOS – multi-worker:**
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4

# Or with Gunicorn + Uvicorn workers
gunicorn main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

**Windows – multi-worker (Gunicorn is not supported on Windows):**
```bat
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

> For production on Windows, consider deploying inside a Docker container
> running Linux, or use a cloud platform (Railway, Render, Azure App Service).
