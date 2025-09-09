from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
import uvicorn
import time
from typing import Dict, Any
import logging
import redis
import json
import hashlib
import random
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
import time

# Import our ML models
from models.sentiment import predict_sentiment
from models.sentiment_versioned import predict_sentiment_versioned
from models.regression import predict_regression
from models.computer_vision import predict_computer_vision
from models.time_series import predict_time_series

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Redis configuration - use environment variables for Docker compatibility
import os
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("REDIS_DB", "0"))
CACHE_EXPIRY_SECONDS = 3600  # 1 hour

# Prometheus metrics
REQUEST_COUNT = Counter(
    'requests_total', 
    'Total number of HTTP requests',
    ['method', 'endpoint', 'status_code']
)

REQUEST_DURATION = Histogram(
    'request_duration_seconds',
    'HTTP request duration in seconds',
    ['method', 'endpoint']
)

PREDICTION_COUNT = Counter(
    'predictions_total',
    'Total number of predictions made',
    ['model_name', 'cache_hit']
)

CANARY_COUNT = Counter(
    'canary_requests_total',
    'Total number of canary requests',
    ['model_name', 'version_used', 'routing_decision']
)

# Initialize Redis connection
try:
    logger.info(f"Attempting to connect to Redis at {REDIS_HOST}:{REDIS_PORT}")
    redis_client = redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        db=REDIS_DB,
        decode_responses=True,
        socket_connect_timeout=5,
        socket_timeout=5
    )
    # Test connection
    redis_client.ping()
    logger.info(f"Redis connection established successfully at {REDIS_HOST}:{REDIS_PORT}")
except redis.ConnectionError as e:
    logger.warning(f"Redis connection failed to {REDIS_HOST}:{REDIS_PORT} - {e}. Caching will be disabled.")
    redis_client = None
except Exception as e:
    logger.error(f"Unexpected Redis error connecting to {REDIS_HOST}:{REDIS_PORT} - {e}. Caching will be disabled.")
    redis_client = None

# Initialize FastAPI app
app = FastAPI(
    title="MLModelHub",
    description="Unified ML Model Serving Platform",
    version="1.0.0"
)

# Add CORS middleware for Windows development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus metrics middleware
@app.middleware("http")
async def prometheus_middleware(request, call_next):
    """Middleware to track request metrics for Prometheus"""
    start_time = time.time()
    
    # Process the request
    response = await call_next(request)
    
    # Calculate duration
    duration = time.time() - start_time
    
    # Extract metrics
    method = request.method
    endpoint = request.url.path
    status_code = str(response.status_code)
    
    # Record metrics
    REQUEST_COUNT.labels(method=method, endpoint=endpoint, status_code=status_code).inc()
    REQUEST_DURATION.labels(method=method, endpoint=endpoint).observe(duration)
    
    return response

# Request tracking for monitoring
request_count = 0
start_time = time.time()

# Cache utility functions
def generate_cache_key(model_name: str, text: str, version: str = "v1") -> str:
    """Generate a unique cache key for model prediction including version"""
    # Create a hash of the input text for consistent key generation
    text_hash = hashlib.md5(text.encode('utf-8')).hexdigest()
    return f"prediction:{model_name}:{version}:{text_hash}"

def get_cached_prediction(cache_key: str) -> Dict[str, Any]:
    """Retrieve cached prediction from Redis"""
    if redis_client is None:
        return None
    
    try:
        cached_data = redis_client.get(cache_key)
        if cached_data:
            return json.loads(cached_data)
    except Exception as e:
        logger.warning(f"Error retrieving from cache: {e}")
    return None

def store_prediction_in_cache(cache_key: str, prediction: Dict[str, Any]) -> None:
    """Store prediction in Redis cache with expiry"""
    if redis_client is None:
        return
    
    try:
        # Add cache metadata
        cache_data = {
            **prediction,
            "cached_at": time.time(),
            "cache_expiry": CACHE_EXPIRY_SECONDS
        }
        redis_client.setex(cache_key, CACHE_EXPIRY_SECONDS, json.dumps(cache_data))
        logger.info(f"Prediction cached with key: {cache_key}")
    except Exception as e:
        logger.warning(f"Error storing in cache: {e}")

def get_model_predictor(model_name: str, version: str = "v1"):
    """Get the appropriate model predictor function with version support"""
    if model_name == "sentiment":
        if version in ["v1", "v2"]:
            return lambda text: predict_sentiment_versioned(text, version)
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported model version '{version}'. Supported versions: v1, v2")
    elif model_name in ["house_price", "stock_price", "sales_forecast"]:
        # Regression models don't use versioning for now
        return lambda features: predict_regression(model_name, features)
    elif model_name in ["image_classifier", "object_detector", "face_detector"]:
        # Computer vision models don't use versioning for now
        return lambda image_data: predict_computer_vision(model_name, image_data)
    elif model_name in ["stock_forecast", "sales_forecast", "weather_forecast"]:
        # Time series models don't use versioning for now
        return lambda data: predict_time_series(model_name, data)
    else:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")

@app.get("/")
async def root():
    """Root endpoint showing service status"""
    return {"status": "MLModelHub Online", "version": "1.0.0"}

@app.get("/health")
async def health_check():
    """Health check endpoint for monitoring"""
    global request_count, start_time
    uptime = time.time() - start_time
    
    # Check Redis connection status
    redis_status = "connected" if redis_client else "disconnected"
    if redis_client:
        try:
            redis_client.ping()
        except:
            redis_status = "error"
    
    return {
        "status": "healthy", 
        "service": "MLModelHub",
        "uptime_seconds": round(uptime, 2),
        "total_requests": request_count,
        "redis_status": redis_status,
        "cache_enabled": redis_client is not None
    }

@app.post("/api/v1/sentiment")
async def analyze_sentiment(request: Dict[str, str]):
    """
    Sentiment analysis endpoint
    
    Expected input: {"text": "Your text here"}
    Returns: Sentiment analysis results
    """
    global request_count
    request_count += 1
    
    try:
        # Validate input
        if "text" not in request:
            raise HTTPException(status_code=400, detail="Missing 'text' field in request")
        
        text = request["text"]
        if not text or not text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        # Get prediction
        prediction_start_time = time.time()
        result = predict_sentiment(text)
        prediction_time = time.time() - prediction_start_time
        
        # Add metadata
        result["request_id"] = request_count
        result["prediction_time_ms"] = round(prediction_time * 1000, 2)
        result["timestamp"] = time.time()
        
        # Track prediction metric (legacy endpoint - always cache miss)
        PREDICTION_COUNT.labels(model_name="sentiment", cache_hit="false").inc()
        
        logger.info(f"Sentiment analysis completed for request {request_count} in {prediction_time:.3f}s")
        
        return JSONResponse(content=result, status_code=200)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in sentiment analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/api/v1/models")
async def list_models():
    """List available ML models"""
    return {
        "models": [
            # Sentiment Analysis Models
            {
                "id": "sentiment_v1",
                "name": "Sentiment Analysis",
                "version": "1.0.0",
                "type": "text_classification",
                "status": "active",
                "endpoint": "/api/v1/sentiment",
                "cached_endpoint": "/predict/sentiment",
                "header": "X-Model-Version: v1"
            },
            {
                "id": "sentiment_v2",
                "name": "Sentiment Analysis",
                "version": "2.0.0",
                "type": "text_classification",
                "status": "active",
                "endpoint": "/predict/sentiment",
                "header": "X-Model-Version: v2"
            },
            {
                "id": "sentiment_canary",
                "name": "Sentiment Analysis (Canary)",
                "version": "canary",
                "type": "text_classification",
                "status": "active",
                "endpoint": "/predict/sentiment",
                "header": "X-Model-Version: canary",
                "description": "Canary deployment: 10% v2, 90% v1",
                "routing": {
                    "v1": 90,
                    "v2": 10
                }
            },
            # Regression Models
            {
                "id": "house_price",
                "name": "House Price Prediction",
                "version": "1.0.0",
                "type": "regression",
                "status": "active",
                "endpoint": "/predict/house_price",
                "description": "Predicts house prices based on features like bedrooms, bathrooms, square footage, etc."
            },
            {
                "id": "stock_price",
                "name": "Stock Price Prediction",
                "version": "1.0.0",
                "type": "regression",
                "status": "active",
                "endpoint": "/predict/stock_price",
                "description": "Predicts stock prices based on OHLC data and technical indicators"
            },
            {
                "id": "sales_forecast",
                "name": "Sales Forecasting",
                "version": "1.0.0",
                "type": "regression",
                "status": "active",
                "endpoint": "/predict/sales_forecast",
                "description": "Predicts sales based on historical data and marketing spend"
            },
            # Computer Vision Models
            {
                "id": "image_classifier",
                "name": "Image Classification",
                "version": "1.0.0",
                "type": "computer_vision",
                "status": "active",
                "endpoint": "/predict/image_classifier",
                "description": "Classifies images into categories like animals, vehicles, objects"
            },
            {
                "id": "object_detector",
                "name": "Object Detection",
                "version": "1.0.0",
                "type": "computer_vision",
                "status": "active",
                "endpoint": "/predict/object_detector",
                "description": "Detects and localizes objects in images with bounding boxes"
            },
            {
                "id": "face_detector",
                "name": "Face Detection",
                "version": "1.0.0",
                "type": "computer_vision",
                "status": "active",
                "endpoint": "/predict/face_detector",
                "description": "Detects faces in images"
            },
            # Time Series Models
            {
                "id": "stock_forecast",
                "name": "Stock Price Forecasting",
                "version": "1.0.0",
                "type": "time_series",
                "status": "active",
                "endpoint": "/predict/stock_forecast",
                "description": "Forecasts future stock prices using time series analysis"
            },
            {
                "id": "weather_forecast",
                "name": "Weather Forecasting",
                "version": "1.0.0",
                "type": "time_series",
                "status": "active",
                "endpoint": "/predict/weather_forecast",
                "description": "Forecasts weather conditions using historical weather data"
            }
        ],
        "total_models": 12,
        "categories": {
            "text_classification": 3,
            "regression": 3,
            "computer_vision": 3,
            "time_series": 2
        }
    }

@app.get("/api/v1/models/sentiment_v1")
async def get_model_info():
    """Get detailed information about the sentiment analysis model"""
    return {
        "model_id": "sentiment_v1",
        "name": "Sentiment Analysis",
        "version": "1.0.0",
        "type": "text_classification",
        "description": "TextBlob-based sentiment analysis model",
        "input_format": "JSON with 'text' field",
        "output_format": "JSON with sentiment score and label",
        "endpoint": "/api/v1/sentiment",
        "status": "active"
    }

def validate_and_prepare_input(model_name: str, request: Dict[str, Any], version: str) -> tuple:
    """
    Validate and prepare input data based on model type
    
    Args:
        model_name: Name of the model
        request: Request data
        version: Model version
        
    Returns:
        Tuple of (processed_input_data, cache_key)
    """
    if model_name == "sentiment":
        # Text classification models
        if "text" not in request:
            raise HTTPException(status_code=400, detail="Missing 'text' field in request")
        
        text = request["text"]
        if not text or not text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        return text, None
    
    elif model_name in ["house_price", "stock_price", "sales_forecast"]:
        # Regression models
        if "features" not in request:
            raise HTTPException(status_code=400, detail="Missing 'features' field in request")
        
        features = request["features"]
        if not isinstance(features, dict):
            raise HTTPException(status_code=400, detail="Features must be a dictionary")
        
        # Create cache key from features
        features_str = json.dumps(features, sort_keys=True)
        cache_key = generate_cache_key(model_name, features_str, version)
        return features, cache_key
    
    elif model_name in ["image_classifier", "object_detector", "face_detector"]:
        # Computer vision models
        if "image" not in request:
            raise HTTPException(status_code=400, detail="Missing 'image' field in request")
        
        image_data = request["image"]
        if not image_data:
            raise HTTPException(status_code=400, detail="Image data cannot be empty")
        
        # Create cache key from image hash
        image_hash = hashlib.md5(image_data.encode('utf-8')).hexdigest()
        cache_key = generate_cache_key(model_name, image_hash, version)
        return image_data, cache_key
    
    elif model_name in ["stock_forecast", "sales_forecast", "weather_forecast"]:
        # Time series models
        if "data" not in request:
            raise HTTPException(status_code=400, detail="Missing 'data' field in request")
        
        data = request["data"]
        if not isinstance(data, list) or len(data) == 0:
            raise HTTPException(status_code=400, detail="Data must be a non-empty list")
        
        # Create cache key from data
        data_str = json.dumps(data, sort_keys=True)
        cache_key = generate_cache_key(model_name, data_str, version)
        return data, cache_key
    
    else:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")

def determine_canary_version(model_name: str, requested_version: str) -> str:
    """
    Determine which version to use for canary deployment
    
    Args:
        model_name: Name of the model
        requested_version: Version requested in header
    
    Returns:
        Actual version to use (v1, v2, or canary routing decision)
    """
    if requested_version == "canary":
        # 10% chance for v2, 90% chance for v1
        if random.random() < 0.1:
            selected_version = "v2"
            routing_decision = "canary_v2"
        else:
            selected_version = "v1"
            routing_decision = "canary_v1"
        
        # Log canary routing decision
        logger.info(f"Canary request for {model_name}: {requested_version} -> {selected_version} (routing: {routing_decision})")
        
        # Track canary metrics
        CANARY_COUNT.labels(
            model_name=model_name, 
            version_used=selected_version, 
            routing_decision=routing_decision
        ).inc()
        
        return selected_version
    else:
        return requested_version

@app.post("/predict/{model_name}")
async def predict_with_cache(
    model_name: str, 
    request: Dict[str, Any], 
    x_model_version: str = Header("v1", alias="X-Model-Version")
):
    """
    Generic prediction endpoint with Redis caching, model versioning, and canary deployment
    
    Args:
        model_name: Name of the model to use
        request: JSON with appropriate input data based on model type:
            - Text models: {"text": "input text"}
            - Regression models: {"features": {"feature1": value1, "feature2": value2}}
            - Computer vision: {"image": "base64_encoded_image"}
            - Time series: {"data": [{"timestamp": "...", "value": 123, ...}]}
        x_model_version: Model version to use (v1, v2, or canary) - passed via X-Model-Version header
    
    Returns:
        Cached result if available, otherwise runs model and caches result
    """
    global request_count
    request_count += 1
    
    try:
        # Determine actual version to use (handles canary routing)
        actual_version = determine_canary_version(model_name, x_model_version)
        
        # Validate input based on model type
        input_data, cache_key = validate_and_prepare_input(model_name, request, actual_version)
        
        # Generate cache key including actual version used
        if not cache_key:
            cache_key = generate_cache_key(model_name, str(input_data), actual_version)
        
        # Check cache first
        cached_result = get_cached_prediction(cache_key)
        if cached_result:
            logger.info(f"Cache hit for model '{model_name}' version '{actual_version}' (requested: {x_model_version}) with key: {cache_key}")
            # Add cache hit indicator and canary info
            cached_result["cache_hit"] = True
            cached_result["request_id"] = request_count
            cached_result["timestamp"] = time.time()
            cached_result["requested_version"] = x_model_version
            cached_result["actual_version"] = actual_version
            if x_model_version == "canary":
                cached_result["canary_routing"] = True
            
            # Track prediction metric (cache hit)
            PREDICTION_COUNT.labels(model_name=f"{model_name}_{actual_version}", cache_hit="true").inc()
            
            return JSONResponse(content=cached_result, status_code=200)
        
        # Cache miss - run the model
        logger.info(f"Cache miss for model '{model_name}' version '{actual_version}' (requested: {x_model_version}), running prediction...")
        
        # Get the appropriate model predictor with actual version
        predictor = get_model_predictor(model_name, actual_version)
        
        # Run prediction
        prediction_start_time = time.time()
        result = predictor(input_data)
        prediction_time = time.time() - prediction_start_time
        
        # Add metadata
        result["request_id"] = request_count
        result["prediction_time_ms"] = round(prediction_time * 1000, 2)
        result["timestamp"] = time.time()
        result["cache_hit"] = False
        result["model_name"] = model_name
        result["requested_version"] = x_model_version
        result["actual_version"] = actual_version
        if x_model_version == "canary":
            result["canary_routing"] = True
        
        # Store in cache
        store_prediction_in_cache(cache_key, result)
        
        # Track prediction metric (cache miss)
        PREDICTION_COUNT.labels(model_name=f"{model_name}_{actual_version}", cache_hit="false").inc()
        
        logger.info(f"Prediction completed for model '{model_name}' version '{actual_version}' (requested: {x_model_version}) in {prediction_time:.3f}s and cached")
        
        return JSONResponse(content=result, status_code=200)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in prediction for model '{model_name}': {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/metrics")
async def get_metrics():
    """
    Prometheus metrics endpoint
    
    Returns:
        Prometheus-formatted metrics for monitoring
    """
    return Response(
        generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )

if __name__ == "__main__":
    logger.info("Starting MLModelHub API Gateway...")
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )