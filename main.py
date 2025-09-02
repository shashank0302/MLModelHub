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
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
import time

# Import our sentiment analysis models
from models.sentiment import predict_sentiment
from models.sentiment_versioned import predict_sentiment_versioned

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
            }
        ],
        "total_models": 2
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

@app.post("/predict/{model_name}")
async def predict_with_cache(
    model_name: str, 
    request: Dict[str, str], 
    x_model_version: str = Header("v1", alias="X-Model-Version")
):
    """
    Generic prediction endpoint with Redis caching and model versioning
    
    Args:
        model_name: Name of the model to use (e.g., 'sentiment')
        request: JSON with 'text' field containing input text
        x_model_version: Model version to use (v1 or v2) - passed via X-Model-Version header
    
    Returns:
        Cached result if available, otherwise runs model and caches result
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
        
        # Generate cache key including version
        cache_key = generate_cache_key(model_name, text, x_model_version)
        
        # Check cache first
        cached_result = get_cached_prediction(cache_key)
        if cached_result:
            logger.info(f"Cache hit for model '{model_name}' version '{x_model_version}' with key: {cache_key}")
            # Add cache hit indicator
            cached_result["cache_hit"] = True
            cached_result["request_id"] = request_count
            cached_result["timestamp"] = time.time()
            
            # Track prediction metric (cache hit)
            PREDICTION_COUNT.labels(model_name=f"{model_name}_{x_model_version}", cache_hit="true").inc()
            
            return JSONResponse(content=cached_result, status_code=200)
        
        # Cache miss - run the model
        logger.info(f"Cache miss for model '{model_name}' version '{x_model_version}', running prediction...")
        
        # Get the appropriate model predictor with version
        predictor = get_model_predictor(model_name, x_model_version)
        
        # Run prediction
        prediction_start_time = time.time()
        result = predictor(text)
        prediction_time = time.time() - prediction_start_time
        
        # Add metadata
        result["request_id"] = request_count
        result["prediction_time_ms"] = round(prediction_time * 1000, 2)
        result["timestamp"] = time.time()
        result["cache_hit"] = False
        result["model_name"] = model_name
        result["model_version"] = x_model_version
        
        # Store in cache
        store_prediction_in_cache(cache_key, result)
        
        # Track prediction metric (cache miss)
        PREDICTION_COUNT.labels(model_name=f"{model_name}_{x_model_version}", cache_hit="false").inc()
        
        logger.info(f"Prediction completed for model '{model_name}' version '{x_model_version}' in {prediction_time:.3f}s and cached")
        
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