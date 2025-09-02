# MLModelHub - Unified ML Model Serving Platform

A FastAPI-based API gateway for serving multiple machine learning models with Redis caching, Prometheus metrics, Grafana monitoring, and Docker containerization.

## 🚀 Features

- **Unified API Gateway**: Single endpoint for multiple ML models
- **Sentiment Analysis**: TextBlob-based sentiment analysis model
- **Redis Caching**: Intelligent caching with 1-hour expiry for improved performance
- **Prometheus Metrics**: Comprehensive monitoring with request tracking, latency histograms, and prediction counters
- **Grafana Dashboards**: Real-time visualization of API performance and metrics
- **Docker Support**: Full containerization with Docker Compose for easy deployment
- **Health Checks**: Built-in health monitoring with Redis status
- **Error Handling**: Comprehensive error handling and validation
- **CORS Support**: Cross-origin resource sharing for web applications

## 📁 Project Structure

```
MLModelHub/
├── main.py                    # FastAPI application entry point
├── requirements.txt           # Python dependencies
├── Dockerfile                 # Docker image configuration
├── docker-compose.yml         # Multi-container orchestration
├── models/
│   ├── sentiment.py          # Sentiment analysis model implementation
│   └── sentiment_v1.pkl      # Saved model file
├── tests/                     # All test and demo scripts
│   ├── test_api.py           # API endpoint testing
│   ├── test_dependencies.py  # Dependency verification
│   ├── test_docker_redis.py  # Redis integration testing
│   ├── test_model_verification.py # Model functionality testing
│   ├── test_monitoring_stack.py   # Full monitoring stack testing
│   ├── test_prometheus_metrics.py # Prometheus metrics testing
│   └── demo_metrics.py       # Demo traffic generator
├── monitoring/                # Monitoring configuration
│   ├── prometheus.yml        # Prometheus server configuration
│   └── grafana/
│       └── provisioning/
│           ├── datasources/
│           │   └── prometheus.yml
│           └── dashboards/
│               ├── dashboard.yml
│               └── mlmodelhub-dashboard.json
├── start_monitoring.sh        # Monitoring stack startup script
└── README.md                  # This file
```

## 🛠️ Installation

1. **Clone the repository** (if using Git):
   ```bash
   git clone <your-repo-url>
   cd MLModelHub
   ```

2. **Create and activate virtual environment**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Unix/MacOS:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Running the Application

### Option 1: Docker (Recommended)

1. **Start the complete stack**:
   ```bash
   docker-compose up -d
   ```

2. **Access the services**:
   - **API**: `http://localhost:8000`
   - **API Docs**: `http://localhost:8000/docs`
   - **Prometheus**: `http://localhost:9090`
   - **Grafana**: `http://localhost:3000` (admin/admin123)

### Option 2: Local Development

1. **Start the API server**:
   ```bash
   python main.py
   ```

2. **Access the API**:
   - API Base URL: `http://localhost:8000`
   - Interactive API docs: `http://localhost:8000/docs`
   - Alternative API docs: `http://localhost:8000/redoc`

## 📡 API Endpoints

### Core Endpoints

- `GET /` - Service status
- `GET /health` - Health check with uptime, request count, and Redis status
- `GET /metrics` - Prometheus metrics endpoint

### Model Management

- `GET /api/v1/models` - List all available models
- `GET /api/v1/models/{model_id}` - Get specific model information

### ML Model Endpoints

- `POST /api/v1/sentiment` - Sentiment analysis (original endpoint)
  - **Input**: `{"text": "Your text here"}`
  - **Output**: Sentiment score, label, and metadata

- `POST /predict/{model_name}` - **NEW**: Cached prediction endpoint with model versioning
  - **Input**: `{"text": "Your text here"}`
  - **Headers**: `X-Model-Version: v1` or `X-Model-Version: v2`
  - **Features**: Redis caching with 1-hour expiry, model versioning
  - **Models**: `sentiment` (v1, v2 available)
  - **Output**: Cached or fresh prediction with metadata

## 🧪 Testing

### Individual Tests

```bash
# API endpoint testing
python tests/test_api.py

# Redis integration testing
python tests/test_docker_redis.py

# Prometheus metrics testing
python tests/test_prometheus_metrics.py

# Full monitoring stack testing
python tests/test_monitoring_stack.py

# Generate demo traffic for metrics
python tests/demo_metrics.py

# Test model versioning functionality
python tests/test_model_versioning.py
```

### Quick Health Check

```bash
# Test all components
python tests/test_monitoring_stack.py
```

**Note**: Make sure the Docker stack is running (`docker-compose up -d`) before executing tests.

## 📊 Example Usage

### Cached Sentiment Analysis with Model Versioning (Recommended)

**Using Model Version v1:**
```bash
curl -X POST "http://localhost:8000/predict/sentiment" \
     -H "Content-Type: application/json" \
     -H "X-Model-Version: v1" \
     -d '{"text": "I love this product!"}'
```

**Using Model Version v2:**
```bash
curl -X POST "http://localhost:8000/predict/sentiment" \
     -H "Content-Type: application/json" \
     -H "X-Model-Version: v2" \
     -d '{"text": "I love this product!"}'
```

**Default (no header - uses v1):**
```bash
curl -X POST "http://localhost:8000/predict/sentiment" \
     -H "Content-Type: application/json" \
     -d '{"text": "I love this product!"}'
```

**Response** (First call - cache miss):
```json
{
  "text": "I love this product!",
  "sentiment_score": 0.5,
  "sentiment_label": "positive",
  "confidence": 0.5,
  "model_version": "v1",
  "request_id": 1,
  "prediction_time_ms": 15.2,
  "timestamp": 1703123456.789,
  "cache_hit": false,
  "cache_key": "sentiment:v1:abc123..."
}
```

**Response** (Second call - cache hit):
```json
{
  "text": "I love this product!",
  "sentiment_score": 0.5,
  "sentiment_label": "positive",
  "confidence": 0.5,
  "model_version": "v1",
  "request_id": 2,
  "prediction_time_ms": 1.2,
  "timestamp": 1703123500.123,
  "cache_hit": true,
  "cache_key": "sentiment:v1:abc123..."
}
```

### Health Check

```bash
curl "http://localhost:8000/health"
```

**Response**:
```json
{
  "status": "healthy",
  "service": "MLModelHub",
  "uptime_seconds": 120.5,
  "total_requests": 15,
  "redis_status": "connected",
  "cache_enabled": true
}
```

### Prometheus Metrics

```bash
curl "http://localhost:8000/metrics"
```

**Response**: Prometheus-formatted metrics including:
- `requests_total` - Total HTTP requests
- `request_duration_seconds` - Request latency histogram
- `predictions_total` - Total predictions by model and cache status

## 🔧 Configuration

### Environment Variables

- **REDIS_HOST**: Redis server host (default: `localhost`)
- **REDIS_PORT**: Redis server port (default: `6379`)
- **REDIS_DB**: Redis database number (default: `0`)

### Docker Services

- **ml-api**: FastAPI application (port 8000)
- **redis**: Redis cache server (port 6379)
- **prometheus**: Metrics collection (port 9090)
- **grafana**: Monitoring dashboard (port 3000)

### Application Settings

- **Host**: `0.0.0.0` (accessible from any IP)
- **Port**: `8000`
- **Reload**: Enabled for development
- **Log Level**: Info
- **Cache Expiry**: 1 hour (3600 seconds)

## 🚧 Current Limitations

- Limited to sentiment analysis models
- No authentication/authorization
- No rate limiting
- No advanced model management features

## 🎯 Next Steps (Phase 4 - Advanced Features)

- [ ] Add more ML models (classification, regression, NLP)
- [ ] Implement authentication and rate limiting
- [ ] Add API key management
- [ ] Implement model A/B testing
- [ ] Add request/response logging
- [ ] Implement model performance monitoring
- [ ] Add batch prediction endpoints

## 🐛 Troubleshooting

### Common Issues

1. **Port already in use**: Change port in `main.py` or kill existing process
2. **Import errors**: Ensure virtual environment is activated
3. **Model loading issues**: Check if `models/` directory exists
4. **Redis connection failed**: Ensure Redis container is running (`docker-compose ps`)
5. **Prometheus targets down**: Check if ml-api container is healthy
6. **Grafana login issues**: Use admin/admin123 credentials

### Docker Issues

```bash
# Check container status
docker-compose ps

# View logs
docker-compose logs ml-api
docker-compose logs redis
docker-compose logs prometheus
docker-compose logs grafana

# Restart services
docker-compose restart
```

### Monitoring Stack

- **Prometheus Targets**: http://localhost:9090/targets
- **Grafana Login**: http://localhost:3000 (admin/admin123)
- **API Health**: http://localhost:8000/health
- **Metrics Endpoint**: http://localhost:8000/metrics

### Logs

The application logs to console with INFO level. Check for:
- Startup messages
- Redis connection status
- Request processing logs
- Cache hit/miss information
- Error messages

## 📊 Monitoring & Caching

### Redis Caching

- **Automatic caching** of model predictions
- **1-hour expiry** for cached results
- **Cache hit/miss tracking** in metrics
- **Fallback behavior** when Redis is unavailable

### Prometheus Metrics

- **requests_total**: Total HTTP requests by method, endpoint, and status
- **request_duration_seconds**: Request latency histogram
- **predictions_total**: Total predictions by model and cache status

### Grafana Dashboard

- **Real-time monitoring** of API performance
- **Request rate** and **response time** graphs
- **Cache efficiency** metrics
- **Error rate** tracking
- **Custom MLModelHub dashboard** with key metrics

### Model Versioning

- **Multiple model versions** supported (v1, v2)
- **Header-based version selection** via `X-Model-Version`
- **Version-specific caching** for optimal performance
- **Backward compatibility** with default v1 version
- **Easy model updates** without breaking existing clients

### Performance Benefits

- **Faster responses** for repeated predictions (cache hits)
- **Reduced model computation** for identical inputs
- **Better resource utilization** with intelligent caching
- **Comprehensive monitoring** for production readiness
- **Version-specific optimization** for different model characteristics

## 📝 Development

- **Code Style**: Follow PEP 8
- **Error Handling**: Use proper HTTP status codes
- **Logging**: Use structured logging for monitoring
- **Testing**: Add tests for new features

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License.
