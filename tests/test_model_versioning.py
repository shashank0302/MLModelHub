#!/usr/bin/env python3
"""
Test script for model versioning functionality
Tests the X-Model-Version header support in the /predict/{model_name} endpoint
"""

import requests
import json
import time

# Configuration
API_BASE_URL = "http://localhost:8000"
TEST_TEXT = "I absolutely love this amazing product! It's incredible!"

def test_model_versioning():
    """Test model versioning with different versions"""
    print("🧪 Testing Model Versioning Functionality")
    print("=" * 50)
    
    # Test data
    test_cases = [
        {
            "text": "I absolutely love this amazing product! It's incredible!",
            "expected_sentiment": "positive"
        },
        {
            "text": "This is terrible and awful! I hate it!",
            "expected_sentiment": "negative"
        },
        {
            "text": "The product is okay, nothing special.",
            "expected_sentiment": "neutral"
        }
    ]
    
    versions = ["v1", "v2"]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n📝 Test Case {i}: '{test_case['text']}'")
        print("-" * 40)
        
        for version in versions:
            print(f"\n🔍 Testing Model Version: {version}")
            
            try:
                # Make request with version header
                headers = {
                    "Content-Type": "application/json",
                    "X-Model-Version": version
                }
                
                payload = {"text": test_case["text"]}
                
                response = requests.post(
                    f"{API_BASE_URL}/predict/sentiment",
                    headers=headers,
                    json=payload,
                    timeout=10
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    print(f"✅ Success!")
                    print(f"   Sentiment: {result.get('sentiment_label', 'N/A')}")
                    print(f"   Score: {result.get('sentiment_score', 'N/A')}")
                    print(f"   Model Version: {result.get('model_version', 'N/A')}")
                    print(f"   Cache Hit: {result.get('cache_hit', 'N/A')}")
                    print(f"   Prediction Time: {result.get('prediction_time_ms', 'N/A')}ms")
                    
                    # Verify version is correct
                    if result.get('model_version') == version:
                        print(f"   ✅ Version match: {version}")
                    else:
                        print(f"   ❌ Version mismatch: expected {version}, got {result.get('model_version')}")
                    
                else:
                    print(f"❌ Request failed with status {response.status_code}")
                    print(f"   Error: {response.text}")
                    
            except requests.exceptions.RequestException as e:
                print(f"❌ Request error: {e}")
            except Exception as e:
                print(f"❌ Unexpected error: {e}")
    
    # Test cache behavior with same text
    print(f"\n🔄 Testing Cache Behavior")
    print("-" * 40)
    
    test_text = "This is a test for caching behavior."
    
    for version in versions:
        print(f"\n🔍 Testing Cache for Version: {version}")
        
        # First request (should be cache miss)
        headers = {"Content-Type": "application/json", "X-Model-Version": version}
        payload = {"text": test_text}
        
        try:
            response1 = requests.post(
                f"{API_BASE_URL}/predict/sentiment",
                headers=headers,
                json=payload,
                timeout=10
            )
            
            if response1.status_code == 200:
                result1 = response1.json()
                print(f"   First request - Cache Hit: {result1.get('cache_hit', 'N/A')}")
                
                # Second request (should be cache hit)
                response2 = requests.post(
                    f"{API_BASE_URL}/predict/sentiment",
                    headers=headers,
                    json=payload,
                    timeout=10
                )
                
                if response2.status_code == 200:
                    result2 = response2.json()
                    print(f"   Second request - Cache Hit: {result2.get('cache_hit', 'N/A')}")
                    
                    if result1.get('cache_hit') == False and result2.get('cache_hit') == True:
                        print(f"   ✅ Cache working correctly for {version}")
                    else:
                        print(f"   ❌ Cache not working as expected for {version}")
                else:
                    print(f"   ❌ Second request failed: {response2.status_code}")
            else:
                print(f"   ❌ First request failed: {response1.status_code}")
                
        except Exception as e:
            print(f"   ❌ Error testing cache: {e}")

def test_invalid_version():
    """Test with invalid model version"""
    print(f"\n🚫 Testing Invalid Model Version")
    print("-" * 40)
    
    headers = {
        "Content-Type": "application/json",
        "X-Model-Version": "v3"  # Invalid version
    }
    
    payload = {"text": "This should fail with invalid version."}
    
    try:
        response = requests.post(
            f"{API_BASE_URL}/predict/sentiment",
            headers=headers,
            json=payload,
            timeout=10
        )
        
        if response.status_code == 400:
            print("✅ Correctly rejected invalid version")
            print(f"   Error: {response.json().get('detail', 'N/A')}")
        else:
            print(f"❌ Expected 400 error, got {response.status_code}")
            print(f"   Response: {response.text}")
            
    except Exception as e:
        print(f"❌ Error testing invalid version: {e}")

def test_models_endpoint():
    """Test the updated models endpoint"""
    print(f"\n📋 Testing Models Endpoint")
    print("-" * 40)
    
    try:
        response = requests.get(f"{API_BASE_URL}/api/v1/models", timeout=10)
        
        if response.status_code == 200:
            result = response.json()
            models = result.get('models', [])
            
            print(f"✅ Found {len(models)} models:")
            for model in models:
                print(f"   - {model.get('id', 'N/A')}: {model.get('name', 'N/A')} v{model.get('version', 'N/A')}")
                print(f"     Header: {model.get('header', 'N/A')}")
            
            # Check if both versions are listed
            model_ids = [model.get('id') for model in models]
            if 'sentiment_v1' in model_ids and 'sentiment_v2' in model_ids:
                print("✅ Both sentiment model versions are listed")
            else:
                print("❌ Missing sentiment model versions")
                
        else:
            print(f"❌ Models endpoint failed: {response.status_code}")
            
    except Exception as e:
        print(f"❌ Error testing models endpoint: {e}")

def main():
    """Run all tests"""
    print("🚀 Starting Model Versioning Tests")
    print("=" * 60)
    
    # Check if API is running
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            print("✅ API is running and healthy")
        else:
            print("❌ API health check failed")
            return
    except Exception as e:
        print(f"❌ Cannot connect to API: {e}")
        print("Make sure the API is running with: docker-compose up -d")
        return
    
    # Run tests
    test_models_endpoint()
    test_model_versioning()
    test_invalid_version()
    
    print(f"\n🎉 Model Versioning Tests Completed!")
    print("=" * 60)

if __name__ == "__main__":
    main()
