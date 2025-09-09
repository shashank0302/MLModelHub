#!/bin/bash

echo "Starting MLModelHub..."
echo

# Check if Docker is running
if ! docker version >/dev/null 2>&1; then
    echo "ERROR: Docker is not running or not installed!"
    echo "Please start Docker and try again."
    exit 1
fi

echo "Docker is running. Starting services..."
echo

# Build and start containers
echo "Building and starting containers..."
docker-compose up --build -d

echo
echo "Waiting for services to start..."
sleep 30

echo
echo "Checking service health..."
python3 quick_test.py

echo
echo "Services started! Access points:"
echo "- API: http://localhost:8000"
echo "- Grafana: http://localhost:3000 (admin/admin123)"
echo "- Prometheus: http://localhost:9090"
echo
echo "To stop services: docker-compose down"
echo "To view logs: docker-compose logs -f"
echo
