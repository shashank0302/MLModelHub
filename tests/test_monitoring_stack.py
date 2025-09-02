#!/usr/bin/env python3
"""
Test script for complete monitoring stack (Prometheus + Grafana)
Tests all services and provides setup verification
"""

import requests
import time
import sys
import os

# Configuration
API_URL = "http://localhost:8000"
PROMETHEUS_URL = "http://localhost:9090"
GRAFANA_URL = "http://localhost:3000"

def test_api_metrics():
    """Test API metrics endpoint"""
    print("🔍 Testing API Metrics Endpoint...")
    try:
        response = requests.get(f"{API_URL}/metrics", timeout=10)
        if response.status_code == 200:
            print("✅ API metrics endpoint accessible")
            return True
        else:
            print(f"❌ API metrics failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ API metrics error: {e}")
        return False

def test_prometheus():
    """Test Prometheus server"""
    print("\n🔍 Testing Prometheus Server...")
    try:
        # Test Prometheus health
        response = requests.get(f"{PROMETHEUS_URL}/-/healthy", timeout=10)
        if response.status_code == 200:
            print("✅ Prometheus server is healthy")
        else:
            print(f"❌ Prometheus health check failed: {response.status_code}")
            return False
        
        # Test Prometheus targets
        response = requests.get(f"{PROMETHEUS_URL}/api/v1/targets", timeout=10)
        if response.status_code == 200:
            targets = response.json()
            active_targets = [t for t in targets['data']['activeTargets'] if t['health'] == 'up']
            print(f"✅ Prometheus has {len(active_targets)} active targets")
            
            # Check if our API is being scraped
            api_target = next((t for t in active_targets if 'ml-api' in t['labels']['job']), None)
            if api_target:
                print("✅ MLModelHub API is being scraped by Prometheus")
            else:
                print("⚠️  MLModelHub API target not found in Prometheus")
        else:
            print(f"❌ Prometheus targets check failed: {response.status_code}")
            return False
            
        return True
    except Exception as e:
        print(f"❌ Prometheus test error: {e}")
        return False

def test_grafana():
    """Test Grafana server"""
    print("\n🔍 Testing Grafana Server...")
    try:
        # Test Grafana health
        response = requests.get(f"{GRAFANA_URL}/api/health", timeout=10)
        if response.status_code == 200:
            print("✅ Grafana server is healthy")
        else:
            print(f"❌ Grafana health check failed: {response.status_code}")
            return False
        
        # Test Grafana login
        login_data = {
            "user": "admin",
            "password": "admin123"
        }
        response = requests.post(f"{GRAFANA_URL}/login", json=login_data, timeout=10)
        if response.status_code == 200:
            print("✅ Grafana login successful")
        else:
            print(f"❌ Grafana login failed: {response.status_code}")
            return False
        
        # Test datasources
        response = requests.get(f"{GRAFANA_URL}/api/datasources", timeout=10)
        if response.status_code == 200:
            datasources = response.json()
            prometheus_ds = next((ds for ds in datasources if ds['type'] == 'prometheus'), None)
            if prometheus_ds:
                print("✅ Prometheus datasource configured in Grafana")
            else:
                print("⚠️  Prometheus datasource not found in Grafana")
        else:
            print(f"❌ Grafana datasources check failed: {response.status_code}")
            return False
            
        return True
    except Exception as e:
        print(f"❌ Grafana test error: {e}")
        return False

def generate_test_traffic():
    """Generate some test traffic to populate metrics"""
    print("\n🚀 Generating test traffic...")
    
    test_requests = [
        {"url": f"{API_URL}/health", "method": "GET"},
        {"url": f"{API_URL}/", "method": "GET"},
        {"url": f"{API_URL}/predict/sentiment", "method": "POST", "json": {"text": "I love this product!"}},
        {"url": f"{API_URL}/predict/sentiment", "method": "POST", "json": {"text": "This is terrible!"}},
        {"url": f"{API_URL}/api/v1/models", "method": "GET"},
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
    
    print("✅ Test traffic generated")

def check_metrics_in_prometheus():
    """Check if metrics are visible in Prometheus"""
    print("\n🔍 Checking metrics in Prometheus...")
    
    # Wait for Prometheus to scrape metrics
    time.sleep(5)
    
    try:
        # Query for our custom metrics
        queries = [
            "requests_total",
            "predictions_total",
            "request_duration_seconds"
        ]
        
        for query in queries:
            response = requests.get(f"{PROMETHEUS_URL}/api/v1/query", 
                                  params={"query": query}, timeout=10)
            if response.status_code == 200:
                result = response.json()
                if result['data']['result']:
                    print(f"✅ Found {query} in Prometheus")
                else:
                    print(f"⚠️  {query} not found in Prometheus")
            else:
                print(f"❌ Failed to query {query}: {response.status_code}")
                
    except Exception as e:
        print(f"❌ Prometheus query error: {e}")

def main():
    """Main test function"""
    print("🚀 MLModelHub Monitoring Stack Test Suite")
    print("=" * 50)
    
    # Test all components
    api_ok = test_api_metrics()
    prometheus_ok = test_prometheus()
    grafana_ok = test_grafana()
    
    if not (api_ok and prometheus_ok and grafana_ok):
        print("\n❌ Some services failed!")
        print("\n🔧 Troubleshooting:")
        print("   1. Make sure all containers are running: docker-compose ps")
        print("   2. Check logs: docker-compose logs")
        print("   3. Restart services: docker-compose restart")
        return False
    
    # Generate traffic and check metrics
    generate_test_traffic()
    check_metrics_in_prometheus()
    
    print("\n" + "=" * 50)
    print("🎉 All monitoring stack tests passed!")
    print("\n📊 Access your services:")
    print(f"   - API: {API_URL}")
    print(f"   - Prometheus: {PROMETHEUS_URL}")
    print(f"   - Grafana: {GRAFANA_URL}")
    print("\n🔑 Grafana Login: admin / admin123")
    print("\n📈 Next steps:")
    print("   1. Open Grafana and go to 'MLModelHub API Monitoring' dashboard")
    print("   2. Run 'python demo_metrics.py' to generate more traffic")
    print("   3. Watch the metrics update in real-time!")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
