"""
MLOps REST API: Arabic Bookstore Sales Prediction
Serves the trained model via HTTP requests
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Arabic Bookstore Sales Prediction API",
    description="Predict book sales based on neighborhood and book features",
    version="1.0.0"
)

# Load the trained model
logger.info("Loading model...")
try:
    model = joblib.load("bookstore_model.pkl")
    logger.info("✓ Model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    raise

# Define request/response schemas
class PredictionRequest(BaseModel):
    """Input data for prediction"""
    arab_population_pct: float
    author_popularity: float
    book_price: float
    reading_level: float
    is_winter: int = 0
    is_ramadan: int = 0
    
    class Config:
        json_schema_extra = {
            "example": {
                "arab_population_pct": 8.1,
                "author_popularity": 0.92,
                "book_price": 22.99,
                "reading_level": 0.70,
                "is_winter": 1,
                "is_ramadan": 0
            }
        }

class PredictionResponse(BaseModel):
    """Output data from prediction"""
    predicted_sales: float
    predicted_revenue: str
    confidence: str

# API Endpoints

@app.get("/")
async def root():
    """Root endpoint with welcome message"""
    return {
        "message": "Arabic Bookstore Sales Prediction API",
        "endpoints": {
            "health": "/health",
            "predict": "/predict (POST)",
            "docs": "/docs"
        }
    }

@app.get("/health")
async def health_check():
    """Check if API and model are running"""
    return {
        "status": "healthy",
        "model_loaded": True,
        "version": "1.0"
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Make a prediction using the trained model
    
    Accepts neighborhood features and book features
    Returns predicted units sold and revenue
    """
    try:
        # Prepare features in correct order
        features = [[
            request.arab_population_pct,
            request.author_popularity,
            request.book_price,
            request.reading_level,
            request.is_winter,
            request.is_ramadan
        ]]
        
        # Make prediction
        prediction = model.predict(features)[0]
        
        # Calculate revenue
        revenue = prediction * request.book_price
        
        # Determine confidence level
        if prediction > 80:
            confidence = "High (>80 books)"
        elif prediction > 40:
            confidence = "Medium (40-80 books)"
        else:
            confidence = "Low (<40 books)"
        
        logger.info(f"Prediction made: {prediction:.0f} books")
        
        return {
            "predicted_sales": round(prediction, 1),
            "predicted_revenue": f"${revenue:.2f}/month",
            "confidence": confidence
        }
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/info")
async def get_info():
    """Get model information"""
    return {
        "model_type": "Linear Regression",
        "features": [
            "arab_population_pct",
            "author_popularity",
            "book_price",
            "reading_level",
            "is_winter",
            "is_ramadan"
        ],
        "expected_accuracy": "R² = 0.87",
        "expected_error": "MAE = 2.5 books"
    }

if __name__ == "__main__":
    import uvicorn
    print("Starting API server...")
    uvicorn.run(app, host="0.0.0.0", port=8000)