"""
Comprehensive Load Testing Suite for MLModelHub
Tests various models under different load conditions and measures performance metrics
"""

import asyncio
import aiohttp
import time
import json
import base64
import random
import statistics
from typing import Dict, List, Any, Tuple
import logging
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
import io

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class TestResult:
    """Data class to store test results"""
    model_name: str
    endpoint: str
    response_time: float
    status_code: int
    success: bool
    error_message: str = ""
    cache_hit: bool = False
    prediction_time_ms: float = 0.0

@dataclass
class LoadTestMetrics:
    """Data class to store aggregated test metrics"""
    total_requests: int
    successful_requests: int
    failed_requests: int
    average_response_time: float
    median_response_time: float
    p95_response_time: float
    p99_response_time: float
    min_response_time: float
    max_response_time: float
    requests_per_second: float
    cache_hit_rate: float
    average_prediction_time: float
    errors: Dict[str, int]

class LoadTester:
    """Comprehensive load testing class for MLModelHub"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.session = None
        self.results: List[TestResult] = []
        
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    def generate_test_data(self, model_name: str) -> Dict[str, Any]:
        """Generate appropriate test data for different model types"""
        if model_name == "sentiment":
            texts = [
                "I love this product! It's amazing!",
                "This is terrible, I hate it.",
                "It's okay, nothing special.",
                "Absolutely fantastic experience!",
                "Worst purchase ever, complete waste of money.",
                "Pretty good, would recommend.",
                "Outstanding quality and service!",
                "Disappointed with the results.",
                "Excellent value for money!",
                "Not impressed at all."
            ]
            return {"text": random.choice(texts)}
        
        elif model_name in ["house_price", "stock_price", "sales_forecast"]:
            if model_name == "house_price":
                return {
                    "features": {
                        "bedrooms": random.randint(1, 6),
                        "bathrooms": random.uniform(1, 4),
                        "sqft_living": random.randint(800, 5000),
                        "sqft_lot": random.randint(5000, 20000),
                        "floors": random.randint(1, 3),
                        "waterfront": random.choice([0, 1]),
                        "view": random.randint(0, 4),
                        "condition": random.randint(1, 5),
                        "grade": random.randint(6, 13),
                        "sqft_above": random.randint(500, 4000),
                        "sqft_basement": random.randint(0, 2000),
                        "yr_built": random.randint(1900, 2023),
                        "yr_renovated": random.randint(0, 2023),
                        "zipcode": random.randint(98001, 98199),
                        "lat": random.uniform(47.0, 48.0),
                        "long": random.uniform(-123.0, -121.0),
                        "sqft_living15": random.randint(800, 5000),
                        "sqft_lot15": random.randint(5000, 20000)
                    }
                }
            elif model_name == "stock_price":
                return {
                    "features": {
                        "open": random.uniform(50, 200),
                        "high": random.uniform(50, 200),
                        "low": random.uniform(50, 200),
                        "volume": random.randint(100000, 10000000),
                        "previous_close": random.uniform(50, 200)
                    }
                }
            else:  # sales_forecast
                return {
                    "features": {
                        "month": random.randint(1, 12),
                        "quarter": random.randint(1, 4),
                        "year": random.randint(2020, 2024),
                        "previous_sales": random.randint(5000, 50000),
                        "marketing_spend": random.randint(1000, 10000),
                        "seasonality": random.uniform(0.5, 1.5)
                    }
                }
        
        elif model_name in ["image_classifier", "object_detector", "face_detector"]:
            # Generate a random test image
            image = Image.new('RGB', (224, 224), color=(
                random.randint(0, 255),
                random.randint(0, 255),
                random.randint(0, 255)
            ))
            
            # Add some random noise
            pixels = np.array(image)
            noise = np.random.randint(0, 50, pixels.shape)
            pixels = np.clip(pixels + noise, 0, 255)
            image = Image.fromarray(pixels.astype('uint8'))
            
            # Convert to base64
            buffer = io.BytesIO()
            image.save(buffer, format='PNG')
            image_data = base64.b64encode(buffer.getvalue()).decode('utf-8')
            
            return {"image": f"data:image/png;base64,{image_data}"}
        
        elif model_name in ["stock_forecast", "sales_forecast", "weather_forecast"]:
            # Generate time series data
            data_points = []
            base_value = random.uniform(50, 200)
            
            for i in range(30):  # 30 data points
                if model_name == "stock_forecast":
                    data_points.append({
                        "timestamp": f"2024-01-{i+1:02d}",
                        "price": base_value + random.uniform(-10, 10),
                        "volume": random.randint(100000, 1000000),
                        "ma_5": base_value + random.uniform(-5, 5),
                        "ma_20": base_value + random.uniform(-3, 3),
                        "rsi": random.uniform(30, 70),
                        "volatility": random.uniform(0.01, 0.05)
                    })
                elif model_name == "sales_forecast":
                    data_points.append({
                        "timestamp": f"2024-01-{i+1:02d}",
                        "sales": base_value + random.uniform(-20, 20),
                        "trend": random.uniform(-1, 1),
                        "seasonality": random.uniform(0.8, 1.2),
                        "marketing_spend": random.randint(1000, 5000),
                        "holiday_indicator": random.choice([0, 1])
                    })
                else:  # weather_forecast
                    data_points.append({
                        "timestamp": f"2024-01-{i+1:02d}",
                        "temperature": base_value + random.uniform(-10, 10),
                        "humidity": random.uniform(30, 80),
                        "pressure": random.uniform(1000, 1020),
                        "wind_speed": random.uniform(0, 20),
                        "precipitation": random.uniform(0, 10)
                    })
            
            return {"data": data_points}
        
        else:
            return {"text": "Test data"}
    
    async def make_request(self, model_name: str, headers: Dict[str, str] = None) -> TestResult:
        """Make a single request to the specified model"""
        start_time = time.time()
        
        try:
            # Generate test data
            test_data = self.generate_test_data(model_name)
            
            # Determine endpoint
            if model_name == "sentiment":
                endpoint = f"{self.base_url}/predict/sentiment"
            else:
                endpoint = f"{self.base_url}/predict/{model_name}"
            
            # Make request
            async with self.session.post(
                endpoint,
                json=test_data,
                headers=headers or {},
                timeout=aiohttp.ClientTimeout(total=30)
            ) as response:
                response_time = time.time() - start_time
                
                # Parse response
                try:
                    response_data = await response.json()
                    prediction_time = response_data.get("prediction_time_ms", 0)
                    cache_hit = response_data.get("cache_hit", False)
                except:
                    prediction_time = 0
                    cache_hit = False
                
                return TestResult(
                    model_name=model_name,
                    endpoint=endpoint,
                    response_time=response_time,
                    status_code=response.status,
                    success=response.status == 200,
                    cache_hit=cache_hit,
                    prediction_time_ms=prediction_time
                )
        
        except Exception as e:
            response_time = time.time() - start_time
            return TestResult(
                model_name=model_name,
                endpoint=endpoint,
                response_time=response_time,
                status_code=0,
                success=False,
                error_message=str(e)
            )
    
    async def run_concurrent_test(self, model_name: str, num_requests: int, 
                                concurrency: int, headers: Dict[str, str] = None) -> List[TestResult]:
        """Run concurrent load test for a specific model"""
        logger.info(f"Starting load test for {model_name}: {num_requests} requests with concurrency {concurrency}")
        
        # Create semaphore to limit concurrency
        semaphore = asyncio.Semaphore(concurrency)
        
        async def limited_request():
            async with semaphore:
                return await self.make_request(model_name, headers)
        
        # Run all requests concurrently
        tasks = [limited_request() for _ in range(num_requests)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Filter out exceptions and convert to TestResult
        valid_results = []
        for result in results:
            if isinstance(result, TestResult):
                valid_results.append(result)
            else:
                valid_results.append(TestResult(
                    model_name=model_name,
                    endpoint="",
                    response_time=0,
                    status_code=0,
                    success=False,
                    error_message=str(result)
                ))
        
        return valid_results
    
    def calculate_metrics(self, results: List[TestResult]) -> LoadTestMetrics:
        """Calculate comprehensive metrics from test results"""
        if not results:
            return LoadTestMetrics(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, {})
        
        successful_results = [r for r in results if r.success]
        failed_results = [r for r in results if not r.success]
        
        response_times = [r.response_time for r in successful_results]
        prediction_times = [r.prediction_time_ms for r in successful_results if r.prediction_time_ms > 0]
        cache_hits = [r for r in successful_results if r.cache_hit]
        
        # Calculate response time percentiles
        if response_times:
            response_times_sorted = sorted(response_times)
            p95_idx = int(len(response_times_sorted) * 0.95)
            p99_idx = int(len(response_times_sorted) * 0.99)
            
            p95_response_time = response_times_sorted[p95_idx] if p95_idx < len(response_times_sorted) else 0
            p99_response_time = response_times_sorted[p99_idx] if p99_idx < len(response_times_sorted) else 0
        else:
            p95_response_time = 0
            p99_response_time = 0
        
        # Calculate error counts
        error_counts = {}
        for result in failed_results:
            error_key = f"{result.status_code}: {result.error_message[:50]}"
            error_counts[error_key] = error_counts.get(error_key, 0) + 1
        
        # Calculate total test duration
        if results:
            total_duration = max(r.response_time for r in results)
        else:
            total_duration = 0
        
        return LoadTestMetrics(
            total_requests=len(results),
            successful_requests=len(successful_results),
            failed_requests=len(failed_results),
            average_response_time=statistics.mean(response_times) if response_times else 0,
            median_response_time=statistics.median(response_times) if response_times else 0,
            p95_response_time=p95_response_time,
            p99_response_time=p99_response_time,
            min_response_time=min(response_times) if response_times else 0,
            max_response_time=max(response_times) if response_times else 0,
            requests_per_second=len(successful_results) / total_duration if total_duration > 0 else 0,
            cache_hit_rate=len(cache_hits) / len(successful_results) if successful_results else 0,
            average_prediction_time=statistics.mean(prediction_times) if prediction_times else 0,
            errors=error_counts
        )
    
    def print_metrics(self, model_name: str, metrics: LoadTestMetrics):
        """Print formatted metrics"""
        print(f"\n{'='*60}")
        print(f"LOAD TEST RESULTS FOR {model_name.upper()}")
        print(f"{'='*60}")
        print(f"Total Requests: {metrics.total_requests}")
        print(f"Successful Requests: {metrics.successful_requests}")
        print(f"Failed Requests: {metrics.failed_requests}")
        print(f"Success Rate: {(metrics.successful_requests/metrics.total_requests)*100:.2f}%")
        print(f"")
        print(f"Response Time Metrics:")
        print(f"  Average: {metrics.average_response_time:.3f}s")
        print(f"  Median: {metrics.median_response_time:.3f}s")
        print(f"  95th Percentile: {metrics.p95_response_time:.3f}s")
        print(f"  99th Percentile: {metrics.p99_response_time:.3f}s")
        print(f"  Min: {metrics.min_response_time:.3f}s")
        print(f"  Max: {metrics.max_response_time:.3f}s")
        print(f"")
        print(f"Performance Metrics:")
        print(f"  Requests/Second: {metrics.requests_per_second:.2f}")
        print(f"  Cache Hit Rate: {metrics.cache_hit_rate*100:.2f}%")
        print(f"  Average Prediction Time: {metrics.average_prediction_time:.2f}ms")
        print(f"")
        
        if metrics.errors:
            print(f"Errors:")
            for error, count in metrics.errors.items():
                print(f"  {error}: {count}")
        
        print(f"{'='*60}")
    
    async def run_comprehensive_test(self):
        """Run comprehensive load tests across all models"""
        print("Starting Comprehensive Load Testing Suite for MLModelHub")
        print("="*80)
        
        # Define test scenarios
        test_scenarios = [
            # (model_name, num_requests, concurrency, description)
            ("sentiment", 100, 10, "Sentiment Analysis - Light Load"),
            ("sentiment", 500, 25, "Sentiment Analysis - Medium Load"),
            ("sentiment", 1000, 50, "Sentiment Analysis - Heavy Load"),
            ("house_price", 200, 20, "House Price Prediction - Medium Load"),
            ("stock_price", 200, 20, "Stock Price Prediction - Medium Load"),
            ("image_classifier", 100, 10, "Image Classification - Light Load"),
            ("object_detector", 100, 10, "Object Detection - Light Load"),
            ("stock_forecast", 100, 10, "Stock Forecasting - Light Load"),
        ]
        
        # Test canary deployment
        canary_scenarios = [
            ("sentiment", 200, 20, "Canary Deployment Test"),
        ]
        
        all_results = {}
        
        # Run regular tests
        for model_name, num_requests, concurrency, description in test_scenarios:
            print(f"\nRunning: {description}")
            results = await self.run_concurrent_test(model_name, num_requests, concurrency)
            metrics = self.calculate_metrics(results)
            all_results[f"{model_name}_{description}"] = metrics
            self.print_metrics(model_name, metrics)
        
        # Run canary tests
        print(f"\n{'='*80}")
        print("TESTING CANARY DEPLOYMENT")
        print(f"{'='*80}")
        
        for model_name, num_requests, concurrency, description in canary_scenarios:
            print(f"\nRunning: {description}")
            headers = {"X-Model-Version": "canary"}
            results = await self.run_concurrent_test(model_name, num_requests, concurrency, headers)
            metrics = self.calculate_metrics(results)
            all_results[f"{model_name}_canary"] = metrics
            self.print_metrics(f"{model_name}_canary", metrics)
        
        # Print summary
        self.print_summary(all_results)
    
    def print_summary(self, all_results: Dict[str, LoadTestMetrics]):
        """Print comprehensive summary of all test results"""
        print(f"\n{'='*80}")
        print("COMPREHENSIVE LOAD TEST SUMMARY")
        print(f"{'='*80}")
        
        # Overall statistics
        total_requests = sum(metrics.total_requests for metrics in all_results.values())
        total_successful = sum(metrics.successful_requests for metrics in all_results.values())
        total_failed = sum(metrics.failed_requests for metrics in all_results.values())
        
        print(f"Overall Statistics:")
        print(f"  Total Requests: {total_requests}")
        print(f"  Total Successful: {total_successful}")
        print(f"  Total Failed: {total_failed}")
        print(f"  Overall Success Rate: {(total_successful/total_requests)*100:.2f}%")
        print(f"")
        
        # Performance by model type
        model_types = {}
        for test_name, metrics in all_results.items():
            model_type = test_name.split('_')[0]
            if model_type not in model_types:
                model_types[model_type] = []
            model_types[model_type].append(metrics)
        
        print(f"Performance by Model Type:")
        for model_type, metrics_list in model_types.items():
            avg_rps = statistics.mean([m.requests_per_second for m in metrics_list])
            avg_response_time = statistics.mean([m.average_response_time for m in metrics_list])
            avg_success_rate = statistics.mean([m.successful_requests/m.total_requests for m in metrics_list])
            
            print(f"  {model_type.upper()}:")
            print(f"    Average RPS: {avg_rps:.2f}")
            print(f"    Average Response Time: {avg_response_time:.3f}s")
            print(f"    Average Success Rate: {avg_success_rate*100:.2f}%")
        
        print(f"\n{'='*80}")

async def main():
    """Main function to run load tests"""
    async with LoadTester() as tester:
        await tester.run_comprehensive_test()

if __name__ == "__main__":
    asyncio.run(main())
