# MLModelHub - Unified Machine Learning Model Serving Platform

A comprehensive, production-ready platform for serving multiple machine learning models with advanced features including canary deployments, caching, monitoring, and load balancing.

## 🚀 Features

### Core Capabilities
- **Multi-Model Support**: Text classification, regression, computer vision, and time series forecasting
- **Model Versioning**: Support for multiple model versions with intelligent routing
- **Canary Deployments**: Gradual rollout with configurable traffic splitting (10% v2, 90% v1)
- **Redis Caching**: Intelligent caching to reduce prediction latency
- **Comprehensive Monitoring**: Prometheus metrics and Grafana dashboards
- **Load Testing**: Built-in stress testing and performance benchmarking
- **Docker Support**: Full containerization with Docker Compose

### Supported Model Types
- **Text Classification**: Sentiment analysis with multiple versions
- **Regression**: House price prediction, stock price prediction, sales forecasting
- **Computer Vision**: Image classification, object detection, face detection
- **Time Series**: Stock forecasting, weather forecasting, sales forecasting

## 🏗️ Architecture

```mermaid
graph TB
    subgraph "Client Layer"
        CLI[CLI Clients]
        WEB[Web Applications]
        API_CLIENT[API Clients]
    end
    
    subgraph "API Gateway"
        FASTAPI[FastAPI Application]
        MIDDLEWARE[Prometheus Middleware]
        CORS[CORS Middleware]
    end
    
    subgraph "Model Layer"
        SENTIMENT[Sentiment Models v1/v2]
        REGRESSION[Regression Models]
        CV[Computer Vision Models]
        TIMESERIES[Time Series Models]
    end
    
    subgraph "Caching Layer"
        REDIS[(Redis Cache)]
    end
    
    subgraph "Monitoring Stack"
        PROMETHEUS[Prometheus]
        GRAFANA[Grafana Dashboard]
    end
    
    subgraph "Deployment"
        DOCKER[Docker Containers]
        COMPOSE[Docker Compose]
    end
    
    CLI --> FASTAPI
    WEB --> FASTAPI
    API_CLIENT --> FASTAPI
    
    FASTAPI --> MIDDLEWARE
    MIDDLEWARE --> CORS
    
    FASTAPI --> SENTIMENT
    FASTAPI --> REGRESSION
    FASTAPI --> CV
    FASTAPI --> TIMESERIES
    
    FASTAPI <--> REDIS
    
    FASTAPI --> PROMETHEUS
    PROMETHEUS --> GRAFANA
    
    FASTAPI --> DOCKER
    REDIS --> DOCKER
    PROMETHEUS --> DOCKER
    GRAFANA --> DOCKER
```

## 📋 Prerequisites

- Docker and Docker Compose
- Python 3.8+ (for local development)
- 4GB+ RAM recommended
- 10GB+ disk space

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone <repository-url>
cd MLModelHub
```

### 2. Build and Start Services
```bash
# Start all services with Docker Compose
docker-compose up --build

# Or start in detached mode
docker-compose up -d --build
```

### 3. Verify Installation
```bash
# Check service health
curl http://localhost:8000/health

# List available models
curl http://localhost:8000/api/v1/models
```

### 4. Access Monitoring Dashboards
- **API Health**: http://localhost:8000/health
- **Prometheus Metrics**: http://localhost:9090
- **Grafana Dashboard**: http://localhost:3000 (admin/admin123)

## 📖 API Usage

### Base URL
```
http://localhost:8000
```

### Authentication
No authentication required for this demo version.

### Model Endpoints

#### 1. Sentiment Analysis
```bash
# Basic sentiment analysis
curl -X POST "http://localhost:8000/predict/sentiment" \
     -H "Content-Type: application/json" \
     -H "X-Model-Version: v1" \
     -d '{"text": "I love this product!"}'

# Canary deployment (10% v2, 90% v1)
curl -X POST "http://localhost:8000/predict/sentiment" \
  -H "Content-Type: application/json" \
  -H "X-Model-Version: canary" \
  -d '{"text": "This is amazing!"}'
```

#### 2. Regression Models
```bash
# House price prediction
curl -X POST "http://localhost:8000/predict/house_price" \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "bedrooms": 3,
      "bathrooms": 2.5,
      "sqft_living": 2000,
      "sqft_lot": 8000,
      "floors": 1,
      "waterfront": 0,
      "view": 0,
      "condition": 3,
      "grade": 7,
      "sqft_above": 1500,
      "sqft_basement": 500,
      "yr_built": 2000,
      "yr_renovated": 0,
      "zipcode": 98001,
      "lat": 47.5,
      "long": -122.3,
      "sqft_living15": 2000,
      "sqft_lot15": 8000
    }
  }'

# Stock price prediction
curl -X POST "http://localhost:8000/predict/stock_price" \
     -H "Content-Type: application/json" \
  -d '{
    "features": {
      "open": 100.0,
      "high": 105.0,
      "low": 95.0,
      "volume": 1000000,
      "previous_close": 98.0
    }
  }'
```

#### 3. Computer Vision Models
```bash
# Image classification (requires base64 encoded image)
curl -X POST "http://localhost:8000/predict/image_classifier" \
  -H "Content-Type: application/json" \
  -d '{
    "image": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
  }'

# Object detection
curl -X POST "http://localhost:8000/predict/object_detector" \
     -H "Content-Type: application/json" \
  -d '{
    "image": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
  }'
```

#### 4. Time Series Forecasting
```bash
# Stock price forecasting
curl -X POST "http://localhost:8000/predict/stock_forecast" \
  -H "Content-Type: application/json" \
  -d '{
    "data": [
      {"timestamp": "2024-01-01", "price": 100, "volume": 1000000, "ma_5": 99, "ma_20": 98, "rsi": 50, "volatility": 0.02},
      {"timestamp": "2024-01-02", "price": 102, "volume": 1200000, "ma_5": 100, "ma_20": 99, "rsi": 55, "volatility": 0.025}
    ]
  }'
```

### Utility Endpoints

#### Health Check
```bash
curl http://localhost:8000/health
```

#### List Models
```bash
curl http://localhost:8000/api/v1/models
```

#### Prometheus Metrics
```bash
curl http://localhost:8000/metrics
```

## 🧪 Testing

### Load Testing
```bash
# Run comprehensive load tests
python tests/load_testing.py

# Run stress tests
python tests/stress_testing.py
```

### Unit Testing
```bash
# Run all tests
python -m pytest tests/

# Run specific test file
python -m pytest tests/test_api.py
```

## 📊 Monitoring

### Prometheus Metrics
The application exposes several key metrics:

- `requests_total`: Total HTTP requests by method, endpoint, and status code
- `request_duration_seconds`: HTTP request duration histogram
- `predictions_total`: Total predictions by model and cache hit status
- `canary_requests_total`: Canary deployment routing decisions

### Grafana Dashboard
Access the pre-configured dashboard at http://localhost:3000:
- Request rate and response time trends
- Error rate monitoring
- Cache hit rates
- Model performance metrics
- Canary deployment traffic distribution

## 🔧 Configuration

### Environment Variables
```bash
# Redis Configuration
REDIS_HOST=redis
REDIS_PORT=6379
REDIS_DB=0

# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
```

### Docker Compose Services
- **ml-api**: Main FastAPI application
- **redis**: Caching layer
- **prometheus**: Metrics collection
- **grafana**: Monitoring dashboard

## 🚀 Deployment

### Production Deployment
1. **Environment Setup**:
   ```bash
   # Set production environment variables
   export REDIS_HOST=your-redis-host
   export REDIS_PORT=6379
   ```

2. **Docker Compose Production**:
   ```bash
   docker-compose -f docker-compose.prod.yml up -d
   ```

3. **Kubernetes** (Optional):
   ```bash
   kubectl apply -f k8s/
   ```

### Scaling
- **Horizontal Scaling**: Deploy multiple API instances behind a load balancer
- **Redis Clustering**: Configure Redis cluster for high availability
- **Model Caching**: Increase cache TTL for frequently accessed models

## 🔍 Troubleshooting

### Common Issues

1. **Redis Connection Failed**:
   ```bash
   # Check Redis container status
   docker-compose ps redis
   
   # View Redis logs
   docker-compose logs redis
   ```

2. **Model Loading Errors**:
   ```bash
   # Check model files exist
   ls -la models/
   
   # View application logs
   docker-compose logs ml-api
   ```

3. **High Memory Usage**:
   ```bash
   # Monitor resource usage
   docker stats
   
   # Adjust cache settings in main.py
   CACHE_EXPIRY_SECONDS = 1800  # Reduce cache time
   ```

### Logs
```bash
# View all service logs
docker-compose logs

# View specific service logs
docker-compose logs ml-api
docker-compose logs redis
docker-compose logs prometheus
docker-compose logs grafana
```

## 📈 Performance Optimization

### Caching Strategy
- **Model Predictions**: Cached for 1 hour by default
- **Cache Keys**: Include model name, version, and input hash
- **Cache Invalidation**: Automatic expiry or manual clearing

### Load Balancing
- **Round Robin**: Distribute requests across multiple API instances
- **Health Checks**: Automatic removal of unhealthy instances
- **Canary Routing**: Gradual traffic migration for new model versions

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- FastAPI for the excellent web framework
- Redis for high-performance caching
- Prometheus and Grafana for monitoring
- Docker for containerization
- The open-source ML community for inspiration

## 📞 Support

For support and questions:
- Create an issue in the GitHub repository
- Check the troubleshooting section above
- Review the monitoring dashboards for system health

---

**MLModelHub** - Making ML model deployment simple, scalable, and observable. 🚀