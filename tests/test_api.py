#!/usr/bin/env python3
"""
Test script for MLModelHub API
Run this after starting the main server to test all endpoints
"""

import requests
import json
import time

BASE_URL = "http://localhost:8000"

def test_root_endpoint():
    """Test the root endpoint"""
    print("Testing root endpoint...")
    response = requests.get(f"{BASE_URL}/")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()

def test_health_endpoint():
    """Test the health check endpoint"""
    print("Testing health endpoint...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()

def test_models_list():
    """Test the models listing endpoint"""
    print("Testing models list endpoint...")
    response = requests.get(f"{BASE_URL}/api/v1/models")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()

def test_model_info():
    """Test the specific model info endpoint"""
    print("Testing model info endpoint...")
    response = requests.get(f"{BASE_URL}/api/v1/models/sentiment_v1")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()

def test_sentiment_analysis():
    """Test the sentiment analysis endpoint"""
    print("Testing sentiment analysis endpoint...")
    
    test_texts = [
        "I love this product! It's amazing!",
        "This is terrible, I hate it.",
        "The product is okay, nothing special."
    ]
    
    for text in test_texts:
        print(f"Testing text: '{text}'")
        payload = {"text": text}
        response = requests.post(f"{BASE_URL}/api/v1/sentiment", json=payload)
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
        print()

def test_error_handling():
    """Test error handling"""
    print("Testing error handling...")
    
    # Test missing text field
    print("Testing missing text field...")
    payload = {}
    response = requests.post(f"{BASE_URL}/api/v1/sentiment", json=payload)
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()
    
    # Test empty text
    print("Testing empty text...")
    payload = {"text": ""}
    response = requests.post(f"{BASE_URL}/api/v1/sentiment", json=payload)
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()

if __name__ == "__main__":
    print("MLModelHub API Test Suite")
    print("=" * 40)
    print()
    
    try:
        test_root_endpoint()
        test_health_endpoint()
        test_models_list()
        test_model_info()
        test_sentiment_analysis()
        test_error_handling()
        
        print("All tests completed!")
        
    except requests.exceptions.ConnectionError:
        print("ERROR: Could not connect to the API server.")
        print("Make sure the server is running on http://localhost:8000")
        print("Run 'python main.py' first to start the server.")
    except Exception as e:
        print(f"ERROR: {str(e)}")
