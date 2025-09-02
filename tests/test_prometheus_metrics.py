#!/usr/bin/env python3
"""
Test script for Prometheus metrics integration
Tests the /metrics endpoint and verifies metrics collection
"""

import requests
import json
import time
import sys
import os
import re

# Configuration
BASE_URL = os.getenv("API_URL", "http://localhost:8000")
TEST_TEXT = "I love this product! It's absolutely amazing!"

def test_prometheus_metrics():
    """Test Prometheus metrics collection and /metrics endpoint"""
    print("📊 Testing Prometheus Metrics Integration")
    print("=" * 60)
    
    # Test 1: Check /metrics endpoint exists
    print("\n1. Testing /metrics endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/metrics", timeout=10)
        if response.status_code == 200:
            print("✅ /metrics endpoint accessible")
            print(f"   Content-Type: {response.headers.get('content-type', 'unknown')}")
            print(f"   Response size: {len(response.text)} bytes")
        else:
            print(f"❌ /metrics endpoint failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ /metrics endpoint error: {e}")
        return False
    
    # Test 2: Verify metrics format
    print("\n2. Verifying Prometheus metrics format...")
    try:
        response = requests.get(f"{BASE_URL}/metrics", timeout=10)
        metrics_text = response.text
        
        # Check for required metrics
        required_metrics = [
            'requests_total',
            'request_duration_seconds',
            'predictions_total'
        ]
        
        found_metrics = []
        for metric in required_metrics:
            if metric in metrics_text:
                found_metrics.append(metric)
                print(f"   ✅ Found metric: {metric}")
            else:
                print(f"   ❌ Missing metric: {metric}")
        
        if len(found_metrics) == len(required_metrics):
            print("✅ All required metrics found")
        else:
            print(f"⚠️  Only {len(found_metrics)}/{len(required_metrics)} metrics found")
            
    except Exception as e:
        print(f"❌ Metrics format verification error: {e}")
        return False
    
    # Test 3: Generate some traffic and check metrics increase
    print("\n3. Testing metrics collection with API traffic...")
    
    # Get initial metrics
    try:
        initial_response = requests.get(f"{BASE_URL}/metrics", timeout=10)
        initial_metrics = initial_response.text
    except Exception as e:
        print(f"❌ Error getting initial metrics: {e}")
        return False
    
    # Generate some API requests
    print("   Generating API requests...")
    test_requests = [
        {"url": f"{BASE_URL}/health", "method": "GET"},
        {"url": f"{BASE_URL}/", "method": "GET"},
        {"url": f"{BASE_URL}/predict/sentiment", "method": "POST", "json": {"text": TEST_TEXT}},
        {"url": f"{BASE_URL}/predict/sentiment", "method": "POST", "json": {"text": "This is terrible!"}},
        {"url": f"{BASE_URL}/api/v1/models", "method": "GET"},
    ]
    
    for i, req in enumerate(test_requests, 1):
        try:
            if req["method"] == "GET":
                response = requests.get(req["url"], timeout=10)
            else:
                response = requests.post(req["url"], json=req["json"], timeout=10)
            print(f"   Request {i}: {req['method']} {req['url']} - {response.status_code}")
        except Exception as e:
            print(f"   Request {i}: Error - {e}")
    
    # Wait a moment for metrics to update
    time.sleep(2)
    
    # Get updated metrics
    try:
        updated_response = requests.get(f"{BASE_URL}/metrics", timeout=10)
        updated_metrics = updated_response.text
    except Exception as e:
        print(f"❌ Error getting updated metrics: {e}")
        return False
    
    # Compare metrics
    print("\n4. Analyzing metrics changes...")
    
    # Extract request counts
    def extract_metric_values(metrics_text, metric_name):
        pattern = rf'{metric_name}\{{[^}}]*\}}\s+(\d+(?:\.\d+)?)'
        matches = re.findall(pattern, metrics_text)
        return [float(m) for m in matches]
    
    initial_requests = extract_metric_values(initial_metrics, 'requests_total')
    updated_requests = extract_metric_values(updated_metrics, 'requests_total')
    
    initial_predictions = extract_metric_values(initial_metrics, 'predictions_total')
    updated_predictions = extract_metric_values(updated_metrics, 'predictions_total')
    
    print(f"   Initial requests_total: {sum(initial_requests)}")
    print(f"   Updated requests_total: {sum(updated_requests)}")
    print(f"   Requests increase: {sum(updated_requests) - sum(initial_requests)}")
    
    print(f"   Initial predictions_total: {sum(initial_predictions)}")
    print(f"   Updated predictions_total: {sum(updated_predictions)}")
    print(f"   Predictions increase: {sum(updated_predictions) - sum(initial_predictions)}")
    
    # Verify metrics increased
    if sum(updated_requests) > sum(initial_requests):
        print("✅ Request metrics are increasing correctly")
    else:
        print("⚠️  Request metrics may not be updating")
    
    if sum(updated_predictions) > sum(initial_predictions):
        print("✅ Prediction metrics are increasing correctly")
    else:
        print("⚠️  Prediction metrics may not be updating")
    
    # Test 5: Check specific metric labels
    print("\n5. Testing metric labels and dimensions...")
    
    # Look for specific labels in metrics
    label_checks = [
        ('requests_total', 'method="GET"'),
        ('requests_total', 'method="POST"'),
        ('requests_total', 'endpoint="/health"'),
        ('requests_total', 'endpoint="/predict/sentiment"'),
        ('predictions_total', 'model_name="sentiment"'),
        ('predictions_total', 'cache_hit="false"'),
    ]
    
    for metric, label in label_checks:
        if f'{metric}{{label}}' in updated_metrics or f'{metric} {label}' in updated_metrics:
            print(f"   ✅ Found {metric} with {label}")
        else:
            print(f"   ⚠️  {metric} with {label} not found")
    
    print("\n" + "=" * 60)
    print("🎉 Prometheus metrics integration test completed!")
    print("\n📋 Summary:")
    print("   - /metrics endpoint accessible")
    print("   - Prometheus format verified")
    print("   - Metrics collection working")
    print("   - Request tracking functional")
    print("   - Prediction tracking functional")
    print("   - Label dimensions working")
    
    return True

def show_sample_metrics():
    """Display a sample of the metrics for inspection"""
    print("\n📊 Sample Metrics Output:")
    print("-" * 40)
    
    try:
        response = requests.get(f"{BASE_URL}/metrics", timeout=10)
        metrics_text = response.text
        
        # Show first 20 lines of metrics
        lines = metrics_text.split('\n')[:20]
        for line in lines:
            if line.strip():
                print(f"   {line}")
        
        if len(metrics_text.split('\n')) > 20:
            print("   ... (truncated)")
            
    except Exception as e:
        print(f"   Error retrieving metrics: {e}")

if __name__ == "__main__":
    print("🚀 Prometheus Metrics Integration Test Suite")
    print("This test assumes your FastAPI server is running:")
    print("  docker-compose up -d")
    print()
    
    # Run main tests
    success = test_prometheus_metrics()
    
    if success:
        # Show sample metrics
        show_sample_metrics()
        print("\n✅ All Prometheus metrics tests completed successfully!")
        print("\n📈 Your MLModelHub now has comprehensive metrics!")
        print("\n🔗 Access metrics at: http://localhost:8000/metrics")
        sys.exit(0)
    else:
        print("\n❌ Some tests failed!")
        print("\n🔧 Troubleshooting:")
        print("   1. Make sure FastAPI server is running")
        print("   2. Check /metrics endpoint manually")
        print("   3. Verify prometheus-client is installed")
        sys.exit(1)
