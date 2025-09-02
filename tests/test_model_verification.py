#!/usr/bin/env python3
"""
Test script to verify the ML model is working correctly
"""

def test_model_loading():
    """Test if the model can be loaded and used"""
    print("Testing ML model loading and prediction...")
    
    try:
        from models.sentiment import predict_sentiment
        
        # Test different types of sentiment
        test_cases = [
            ("I love this product!", "positive"),
            ("I hate this product!", "negative"),
            ("This product is okay.", "neutral"),
            ("Fantastic service!", "positive"),
            ("Terrible quality!", "negative"),
            ("It works as expected.", "neutral")
        ]
        
        print("\nTesting sentiment predictions:")
        print("-" * 50)
        
        for text, expected in test_cases:
            result = predict_sentiment(text)
            
            if "error" in result:
                print(f"❌ Error for '{text}': {result['error']}")
            else:
                actual_label = result.get('sentiment_label', 'unknown')
                confidence = result.get('confidence', 0)
                method = result.get('prediction_method', 'unknown')
                
                status = "✅" if actual_label == expected else "❌"
                print(f"{status} '{text}' -> {actual_label} (expected: {expected})")
                print(f"   Confidence: {confidence}, Method: {method}")
        
        print("\n" + "=" * 50)
        print("Model verification completed!")
        
    except Exception as e:
        print(f"❌ Model test failed: {e}")

def test_model_file():
    """Test if the model file exists and has proper size"""
    import os
    
    print("Testing model file...")
    
    model_path = "models/sentiment_v1.pkl"
    
    if os.path.exists(model_path):
        size = os.path.getsize(model_path)
        print(f"✅ Model file exists: {model_path}")
        print(f"✅ File size: {size} bytes")
        
        if size > 1000:
            print("✅ File size is appropriate for a trained ML model")
        else:
            print("❌ File size is too small for a trained model")
    else:
        print(f"❌ Model file not found: {model_path}")

if __name__ == "__main__":
    print("MLModelHub Model Verification Test")
    print("=" * 50)
    
    test_model_file()
    print()
    test_model_loading()
