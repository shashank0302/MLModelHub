#!/usr/bin/env python3
"""
Test script to verify all dependencies are properly installed
"""

def test_imports():
    """Test if all required packages can be imported"""
    print("Testing package imports...")
    
    try:
        import fastapi
        print("✓ FastAPI imported successfully")
    except ImportError as e:
        print(f"✗ FastAPI import failed: {e}")
    
    try:
        import uvicorn
        print("✓ Uvicorn imported successfully")
    except ImportError as e:
        print(f"✗ Uvicorn import failed: {e}")
    
    try:
        import textblob
        print("✓ TextBlob imported successfully")
    except ImportError as e:
        print(f"✗ TextBlob import failed: {e}")
    
    try:
        import redis
        print("✓ Redis imported successfully")
    except ImportError as e:
        print(f"✗ Redis import failed: {e}")
    
    try:
        import prometheus_client
        print("✓ Prometheus client imported successfully")
    except ImportError as e:
        print(f"✗ Prometheus client import failed: {e}")
    
    try:
        import docker
        print("✓ Docker imported successfully")
    except ImportError as e:
        print(f"✗ Docker import failed: {e}")
    
    try:
        import requests
        print("✓ Requests imported successfully")
    except ImportError as e:
        print(f"✗ Requests import failed: {e}")

def test_sentiment_model():
    """Test if the sentiment model can be imported and used"""
    print("\nTesting sentiment model...")
    
    try:
        from models.sentiment import predict_sentiment
        print("✓ Sentiment model imported successfully")
        
        # Test a simple prediction
        result = predict_sentiment("I love this!")
        print(f"✓ Sentiment prediction test passed: {result}")
        
    except Exception as e:
        print(f"✗ Sentiment model test failed: {e}")

if __name__ == "__main__":
    print("MLModelHub Dependency Test")
    print("=" * 40)
    
    test_imports()
    test_sentiment_model()
    
    print("\nDependency test completed!")
