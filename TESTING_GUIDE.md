# MLModelHub Testing Guide

This guide provides step-by-step instructions to test the entire MLModelHub application.

## 🚀 Quick Start Testing

### Prerequisites
- Docker and Docker Compose installed
- Python 3.8+ (for local testing)
- 4GB+ RAM available
- 10GB+ disk space

### Step 1: Start the Application

```bash
# Navigate to the project directory
cd MLModelHub

# Start all services with Docker Compose
docker-compose up --build -d

# Check if all services are running
docker-compose ps
```

**Expected Output:**
```
Name                     Command               State                    Ports
-----------------------------------------------------------------------------------------
mlmodelhub-api          python main.py        Up (healthy)   0.0.0.0:8000->8000/tcp
mlmodelhub-grafana      /run.sh               Up (healthy)   0.0.0.0:3000->3000/tcp
mlmodelhub-prometheus   /bin/prometheus       Up (healthy)   0.0.0.0:9090->9090/tcp
mlmodelhub-redis        redis-server          Up (healthy)   0.0.0.0:6379->6379/tcp
```

### Step 2: Verify Basic Health

```bash
# Check API health
curl http://localhost:8000/health

# Expected response:
# {
#   "status": "healthy",
#   "service": "MLModelHub",
#   "uptime_seconds": 45.23,
#   "total_requests": 0,
#   "redis_status": "connected",
#   "cache_enabled": true
# }
```

### Step 3: Run the Comprehensive Demo

```bash
# Run the full feature demonstration
python demo_all_features.py
```

This will test:
- ✅ Sentiment analysis with versioning
- ✅ Canary deployment routing
- ✅ Regression models (house price, stock price)
- ✅ Computer vision models
- ✅ Time series forecasting
- ✅ Caching functionality
- ✅ Monitoring and metrics

## 🧪 Detailed Testing Scenarios

### 1. Basic API Testing

#### Test Sentiment Analysis
```bash
# Test v1 model
curl -X POST "http://localhost:8000/predict/sentiment" \
  -H "Content-Type: application/json" \
  -H "X-Model-Version: v1" \
  -d '{"text": "I love this product!"}'

# Test v2 model
curl -X POST "http://localhost:8000/predict/sentiment" \
  -H "Content-Type: application/json" \
  -H "X-Model-Version: v2" \
  -d '{"text": "I love this product!"}'

# Test canary deployment (run multiple times to see routing)
curl -X POST "http://localhost:8000/predict/sentiment" \
  -H "Content-Type: application/json" \
  -H "X-Model-Version: canary" \
  -d '{"text": "I love this product!"}'
```

#### Test Regression Models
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
```

#### Test Computer Vision (requires base64 image)
```bash
# Create a simple test image first
python -c "
import base64
from PIL import Image
import io

# Create a simple test image
img = Image.new('RGB', (224, 224), color=(255, 0, 0))
buffer = io.BytesIO()
img.save(buffer, format='PNG')
img_data = base64.b64encode(buffer.getvalue()).decode('utf-8')

print(f'data:image/png;base64,{img_data}')
" > test_image.txt

# Use the generated image
curl -X POST "http://localhost:8000/predict/image_classifier" \
  -H "Content-Type: application/json" \
  -d "{\"image\": \"$(cat test_image.txt)\"}"
```

### 2. Load Testing

#### Install Python Dependencies (if testing locally)
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

#### Run Load Tests
```bash
# Run comprehensive load testing
python run_tests.py load

# Run stress testing
python run_tests.py stress

# Run all tests
python run_tests.py all
```

### 3. Monitoring Tests

#### Check Prometheus Metrics
```bash
# View raw metrics
curl http://localhost:8000/metrics

# Check specific metrics
curl http://localhost:8000/metrics | grep "requests_total"
curl http://localhost:8000/metrics | grep "canary_requests_total"
```

#### Access Grafana Dashboard
1. Open browser: http://localhost:3000
2. Login: admin / admin123
3. Navigate to "MLModelHub Dashboard"
4. Verify metrics are being collected

#### Check Redis Cache
```bash
# Connect to Redis container
docker exec -it mlmodelhub-redis redis-cli

# List all keys
KEYS *

# Check cache statistics
INFO memory
```

## 🔍 Troubleshooting

### Common Issues and Solutions

#### 1. Services Not Starting
```bash
# Check logs
docker-compose logs

# Check specific service logs
docker-compose logs ml-api
docker-compose logs redis

# Restart services
docker-compose restart
```

#### 2. Port Conflicts
```bash
# Check if ports are in use
netstat -tulpn | grep :8000
netstat -tulpn | grep :3000
netstat -tulpn | grep :9090

# Stop conflicting services or change ports in docker-compose.yml
```

#### 3. Memory Issues
```bash
# Check Docker memory usage
docker stats

# Increase Docker memory limit in Docker Desktop settings
```

#### 4. Model Loading Errors
```bash
# Check if model files exist
ls -la models/

# Check application logs
docker-compose logs ml-api | grep -i error
```

### Health Check Commands

```bash
# Check all services
curl http://localhost:8000/health

# Check Redis connection
docker exec mlmodelhub-redis redis-cli ping

# Check Prometheus
curl http://localhost:9090/-/healthy

# Check Grafana
curl http://localhost:3000/api/health
```

## 📊 Performance Testing

### Load Test Scenarios

#### Light Load (100 requests, 10 concurrent)
```bash
python -c "
import asyncio
import aiohttp

async def light_load_test():
    async with aiohttp.ClientSession() as session:
        tasks = []
        for i in range(100):
            task = session.post(
                'http://localhost:8000/predict/sentiment',
                json={'text': f'Test message {i}'},
                headers={'X-Model-Version': 'v1'}
            )
            tasks.append(task)
        
        responses = await asyncio.gather(*tasks)
        successful = sum(1 for r in responses if r.status == 200)
        print(f'Successful requests: {successful}/100')

asyncio.run(light_load_test())
"
```

#### Medium Load (500 requests, 25 concurrent)
```bash
python run_tests.py load
```

#### Heavy Load (1000+ requests, 50+ concurrent)
```bash
python run_tests.py stress
```

## 🎯 Expected Results

### Successful Test Results Should Show:

1. **API Health**: All endpoints responding with 200 status
2. **Canary Routing**: ~10% v2, ~90% v1 distribution
3. **Caching**: Second identical request should be faster
4. **Load Testing**: 
   - Success rate > 95%
   - Response time < 2 seconds
   - RPS > 10 requests/second
5. **Monitoring**: Metrics visible in Grafana dashboard
6. **Multi-Model**: All model types working correctly

### Performance Benchmarks:

- **Response Time**: < 500ms for cached requests
- **Throughput**: > 50 RPS for sentiment analysis
- **Memory Usage**: < 1GB for all services
- **Cache Hit Rate**: > 80% for repeated requests

## 🚀 Production Readiness Checklist

- [ ] All services start successfully
- [ ] Health checks pass
- [ ] Load tests complete successfully
- [ ] Monitoring dashboards show data
- [ ] Canary deployment works correctly
- [ ] Caching improves performance
- [ ] All model types respond correctly
- [ ] Error handling works properly
- [ ] Logs are being generated
- [ ] Metrics are being collected

## 📞 Getting Help

If you encounter issues:

1. **Check Logs**: `docker-compose logs [service-name]`
2. **Verify Health**: `curl http://localhost:8000/health`
3. **Check Resources**: `docker stats`
4. **Review Configuration**: Check docker-compose.yml
5. **Restart Services**: `docker-compose restart`

---

**Happy Testing!** 🎉
