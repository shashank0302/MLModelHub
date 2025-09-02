#!/usr/bin/env python3
"""
Demo script to generate traffic and show Prometheus metrics in action
"""

import requests
import time
import random

BASE_URL = "http://localhost:8000"

def generate_traffic():
    """Generate various types of API traffic to demonstrate metrics with model versioning"""
    print("🚀 Generating API traffic for metrics demonstration...")
    print("📊 Using both v1 and v2 models randomly for interesting metrics!")
    
    # Sample texts for sentiment analysis
    sample_texts = [
        "I absolutely love this product! It's amazing!",
        "This is the worst thing I've ever bought.",
        "The service was okay, nothing special.",
        "Outstanding quality and excellent customer service!",
        "I hate this with a passion, terrible experience!",
        "Pretty good overall, would recommend.",
        "Fantastic! Exceeded all my expectations!",
        "Disappointed with the quality, not worth the money.",
        "Average product, does what it's supposed to do.",
        "Incredible! Best purchase I've made this year!",
        "This product is absolutely terrible and I regret buying it!",
        "Amazing quality, highly recommend to everyone!",
        "It's okay, nothing to write home about.",
        "Worst customer service experience ever!",
        "Perfect! Exactly what I was looking for!",
        "Mediocre at best, expected more for the price.",
        "Outstanding performance, love every aspect!",
        "Complete waste of money, avoid at all costs!",
        "Decent product, meets basic requirements.",
        "Exceptional value, exceeded all expectations!"
    ]
    
    # Track version usage for reporting
    version_usage = {"v1": 0, "v2": 0}
    
    # Generate traffic
    for i in range(30):  # Increased to 30 requests for more data
        try:
            # Randomly choose endpoint
            if random.random() < 0.8:  # 80% prediction requests (increased)
                text = random.choice(sample_texts)
                
                # Randomly choose model version (v1 or v2)
                model_version = random.choice(["v1", "v2"])
                version_usage[model_version] += 1
                
                # Make request with version header
                headers = {
                    "Content-Type": "application/json",
                    "X-Model-Version": model_version
                }
                
                response = requests.post(
                    f"{BASE_URL}/predict/sentiment",
                    headers=headers,
                    json={"text": text},
                    timeout=10
                )
                
                if response.status_code == 200:
                    result = response.json()
                    cache_status = "HIT" if result.get('cache_hit') else "MISS"
                    print(f"Request {i+1}: POST /predict/sentiment (v{model_version}) - {response.status_code} - Cache: {cache_status}")
                else:
                    print(f"Request {i+1}: POST /predict/sentiment (v{model_version}) - {response.status_code}")
                    
            else:  # 20% other requests
                endpoint = random.choice(["/health", "/", "/api/v1/models"])
                response = requests.get(f"{BASE_URL}{endpoint}", timeout=10)
                print(f"Request {i+1}: GET {endpoint} - {response.status_code}")
            
            # Small delay between requests
            time.sleep(0.3)  # Slightly faster for more traffic
            
        except Exception as e:
            print(f"Request {i+1}: Error - {e}")
    
    print(f"\n📈 Version Usage Summary:")
    print(f"   v1 requests: {version_usage['v1']}")
    print(f"   v2 requests: {version_usage['v2']}")
    print("\n✅ Traffic generation complete!")

def show_metrics_summary():
    """Show a summary of current metrics"""
    print("\n📊 Current Metrics Summary:")
    print("-" * 40)
    
    try:
        response = requests.get(f"{BASE_URL}/metrics", timeout=10)
        metrics_text = response.text
        
        # Parse and display key metrics
        lines = metrics_text.split('\n')
        
        print("🔢 Request Counts:")
        for line in lines:
            if 'requests_total{' in line and not line.startswith('#'):
                print(f"   {line}")
        
        print("\n🎯 Prediction Counts (by version):")
        v1_predictions = 0
        v2_predictions = 0
        for line in lines:
            if 'predictions_total{' in line and not line.startswith('#'):
                print(f"   {line}")
                # Count predictions by version
                if 'sentiment_v1' in line:
                    v1_predictions += 1
                elif 'sentiment_v2' in line:
                    v2_predictions += 1
        
        print(f"\n📊 Version Summary:")
        print(f"   v1 model metrics: {v1_predictions} entries")
        print(f"   v2 model metrics: {v2_predictions} entries")
        
        print("\n⏱️  Request Duration (buckets):")
        for line in lines:
            if 'request_duration_seconds_bucket{' in line and not line.startswith('#'):
                print(f"   {line}")
        
    except Exception as e:
        print(f"Error retrieving metrics: {e}")

if __name__ == "__main__":
    print("📈 Prometheus Metrics Demo")
    print("=" * 30)
    
    # Generate traffic
    generate_traffic()
    
    # Show metrics
    show_metrics_summary()
    
    print("\n🎉 Demo complete!")
    print("📊 What you should see in Grafana:")
    print("   - Separate metrics for sentiment_v1 and sentiment_v2")
    print("   - Different cache hit patterns between versions")
    print("   - Version-specific performance metrics")
    print("\n🔗 Useful links:")
    print("   - Metrics: http://localhost:8000/metrics")
    print("   - Grafana: http://localhost:3000 (admin/admin123)")
    print("   - Prometheus: http://localhost:9090")
    print("\n🧪 Run other tests:")
    print("   - python tests/test_model_versioning.py")
    print("   - python tests/test_prometheus_metrics.py")
