#!/usr/bin/env python3
"""
Quick Test Script for MLModelHub
Runs essential tests to verify the application is working correctly
"""

import requests
import time
import json
from typing import Dict, Any

class QuickTester:
    """Quick tester for MLModelHub"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.session = requests.Session()
    
    def test_health(self) -> bool:
        """Test basic health endpoint"""
        print("🔍 Testing health endpoint...")
        try:
            response = self.session.get(f"{self.base_url}/health", timeout=5)
            if response.status_code == 200:
                data = response.json()
                print(f"✅ Health check passed: {data.get('status', 'unknown')}")
                print(f"   Redis status: {data.get('redis_status', 'unknown')}")
                print(f"   Uptime: {data.get('uptime_seconds', 0):.2f}s")
                return True
            else:
                print(f"❌ Health check failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Health check error: {e}")
            return False
    
    def test_models_list(self) -> bool:
        """Test models listing endpoint"""
        print("\n🔍 Testing models list...")
        try:
            response = self.session.get(f"{self.base_url}/api/v1/models", timeout=5)
            if response.status_code == 200:
                data = response.json()
                print(f"✅ Models list retrieved: {data.get('total_models', 0)} models")
                for category, count in data.get('categories', {}).items():
                    print(f"   {category}: {count} models")
                return True
            else:
                print(f"❌ Models list failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Models list error: {e}")
            return False
    
    def test_sentiment_v1(self) -> bool:
        """Test sentiment analysis v1"""
        print("\n🔍 Testing sentiment analysis v1...")
        try:
            response = self.session.post(
                f"{self.base_url}/predict/sentiment",
                json={"text": "I love this product!"},
                headers={"X-Model-Version": "v1"},
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                print(f"✅ Sentiment v1: {data.get('sentiment_label', 'unknown')} (confidence: {data.get('confidence', 0):.3f})")
                return True
            else:
                print(f"❌ Sentiment v1 failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Sentiment v1 error: {e}")
            return False
    
    def test_sentiment_v2(self) -> bool:
        """Test sentiment analysis v2"""
        print("\n🔍 Testing sentiment analysis v2...")
        try:
            response = self.session.post(
                f"{self.base_url}/predict/sentiment",
                json={"text": "I love this product!"},
                headers={"X-Model-Version": "v2"},
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                print(f"✅ Sentiment v2: {data.get('sentiment_label', 'unknown')} (confidence: {data.get('confidence', 0):.3f})")
                return True
            else:
                print(f"❌ Sentiment v2 failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Sentiment v2 error: {e}")
            return False
    
    def test_canary_deployment(self) -> bool:
        """Test canary deployment routing"""
        print("\n🔍 Testing canary deployment...")
        try:
            v1_count = 0
            v2_count = 0
            
            # Make 20 requests to see routing distribution
            for i in range(20):
                response = self.session.post(
                    f"{self.base_url}/predict/sentiment",
                    json={"text": f"Test message {i}"},
                    headers={"X-Model-Version": "canary"},
                    timeout=10
                )
                if response.status_code == 200:
                    data = response.json()
                    actual_version = data.get('actual_version', 'unknown')
                    if actual_version == 'v1':
                        v1_count += 1
                    elif actual_version == 'v2':
                        v2_count += 1
            
            print(f"✅ Canary routing: v1={v1_count}, v2={v2_count}")
            print(f"   Distribution: v1={v1_count/20*100:.1f}%, v2={v2_count/20*100:.1f}%")
            
            # Should be roughly 90% v1, 10% v2
            if v1_count > 15 and v2_count > 0:
                return True
            else:
                print("⚠️  Canary routing distribution seems off")
                return False
        except Exception as e:
            print(f"❌ Canary deployment error: {e}")
            return False
    
    def test_caching(self) -> bool:
        """Test caching functionality"""
        print("\n🔍 Testing caching...")
        try:
            test_text = "This is a caching test message."
            
            # First request (should be cache miss)
            start_time = time.time()
            response1 = self.session.post(
                f"{self.base_url}/predict/sentiment",
                json={"text": test_text},
                headers={"X-Model-Version": "v1"},
                timeout=10
            )
            time1 = time.time() - start_time
            
            if response1.status_code != 200:
                print(f"❌ First request failed: {response1.status_code}")
                return False
            
            data1 = response1.json()
            cache_hit1 = data1.get('cache_hit', False)
            
            # Second request (should be cache hit)
            start_time = time.time()
            response2 = self.session.post(
                f"{self.base_url}/predict/sentiment",
                json={"text": test_text},
                headers={"X-Model-Version": "v1"},
                timeout=10
            )
            time2 = time.time() - start_time
            
            if response2.status_code != 200:
                print(f"❌ Second request failed: {response2.status_code}")
                return False
            
            data2 = response2.json()
            cache_hit2 = data2.get('cache_hit', False)
            
            print(f"✅ First request: {time1:.3f}s, cache_hit={cache_hit1}")
            print(f"✅ Second request: {time2:.3f}s, cache_hit={cache_hit2}")
            
            if cache_hit2 and time2 < time1:
                improvement = ((time1 - time2) / time1) * 100
                print(f"✅ Caching working: {improvement:.1f}% improvement")
                return True
            else:
                print("⚠️  Caching may not be working optimally")
                return False
        except Exception as e:
            print(f"❌ Caching test error: {e}")
            return False
    
    def test_regression_model(self) -> bool:
        """Test regression model"""
        print("\n🔍 Testing regression model...")
        try:
            response = self.session.post(
                f"{self.base_url}/predict/house_price",
                json={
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
                },
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                prediction = data.get('prediction', 0)
                confidence = data.get('confidence', 0)
                print(f"✅ House price prediction: ${prediction:,.2f} (confidence: {confidence:.3f})")
                return True
            else:
                print(f"❌ Regression model failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Regression model error: {e}")
            return False
    
    def test_metrics(self) -> bool:
        """Test metrics endpoint"""
        print("\n🔍 Testing metrics endpoint...")
        try:
            response = self.session.get(f"{self.base_url}/metrics", timeout=5)
            if response.status_code == 200:
                metrics_text = response.text
                request_count = metrics_text.count('requests_total')
                prediction_count = metrics_text.count('predictions_total')
                canary_count = metrics_text.count('canary_requests_total')
                
                print(f"✅ Metrics available: {request_count} request metrics, {prediction_count} prediction metrics, {canary_count} canary metrics")
                return True
            else:
                print(f"❌ Metrics failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Metrics error: {e}")
            return False
    
    def run_all_tests(self) -> bool:
        """Run all quick tests"""
        print("🚀 Starting MLModelHub Quick Tests")
        print("=" * 50)
        
        tests = [
            ("Health Check", self.test_health),
            ("Models List", self.test_models_list),
            ("Sentiment v1", self.test_sentiment_v1),
            ("Sentiment v2", self.test_sentiment_v2),
            ("Canary Deployment", self.test_canary_deployment),
            ("Caching", self.test_caching),
            ("Regression Model", self.test_regression_model),
            ("Metrics", self.test_metrics),
        ]
        
        results = []
        for test_name, test_func in tests:
            try:
                result = test_func()
                results.append((test_name, result))
            except Exception as e:
                print(f"❌ {test_name} crashed: {e}")
                results.append((test_name, False))
        
        # Print summary
        print("\n" + "=" * 50)
        print("TEST SUMMARY")
        print("=" * 50)
        
        passed = 0
        for test_name, result in results:
            status = "✅ PASS" if result else "❌ FAIL"
            print(f"{test_name}: {status}")
            if result:
                passed += 1
        
        total = len(results)
        print(f"\nOverall: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
        
        if passed == total:
            print("\n🎉 All tests passed! MLModelHub is working correctly.")
            print("\nNext steps:")
            print("- Run comprehensive demo: python demo_all_features.py")
            print("- Run load tests: python run_tests.py load")
            print("- View Grafana dashboard: http://localhost:3000")
        else:
            print(f"\n⚠️  {total-passed} tests failed. Check the logs above for details.")
            print("\nTroubleshooting:")
            print("- Check if services are running: docker-compose ps")
            print("- Check logs: docker-compose logs")
            print("- Restart services: docker-compose restart")
        
        return passed == total

def main():
    """Main function"""
    tester = QuickTester()
    success = tester.run_all_tests()
    exit(0 if success else 1)

if __name__ == "__main__":
    main()
