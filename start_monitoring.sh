#!/bin/bash
# Script to start MLModelHub with complete monitoring stack

echo "🚀 Starting MLModelHub with Monitoring Stack"
echo "============================================="

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "❌ Docker is not running. Please start Docker first."
    exit 1
fi

echo "✅ Docker is running"

# Build and start all services
echo "🔨 Building and starting all services..."
docker-compose up -d --build

# Wait for services to be ready
echo "⏳ Waiting for services to be ready..."
sleep 15

# Check container status
echo "📋 Container status:"
docker-compose ps

echo ""
echo "🎉 MLModelHub with Monitoring is now running!"
echo ""
echo "📊 Services:"
echo "   - API: http://localhost:8000"
echo "   - API Docs: http://localhost:8000/docs"
echo "   - Metrics: http://localhost:8000/metrics"
echo "   - Prometheus: http://localhost:9090"
echo "   - Grafana: http://localhost:3000"
echo ""
echo "🔑 Grafana Login:"
echo "   Username: admin"
echo "   Password: admin123"
echo ""
echo "📈 Quick Start:"
echo "   1. Open Grafana: http://localhost:3000"
echo "   2. Login with admin/admin123"
echo "   3. Go to 'MLModelHub API Monitoring' dashboard"
echo "   4. Generate some traffic: python demo_metrics.py"
echo ""
echo "📋 Useful commands:"
echo "   - View logs: docker-compose logs -f"
echo "   - Stop: docker-compose down"
echo "   - Restart: docker-compose restart"
echo "   - Rebuild: docker-compose up -d --build"
