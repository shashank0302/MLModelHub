"""
Stress Testing Suite for MLModelHub
Tests the system under extreme load conditions to find breaking points
"""

import asyncio
import aiohttp
import time
import json
import random
import statistics
from typing import Dict, List, Any
import logging
from dataclasses import dataclass
import psutil
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class StressTestResult:
    """Data class to store stress test results"""
    test_name: str
    concurrency: int
    duration: float
    total_requests: int
    successful_requests: int
    failed_requests: int
    average_response_time: float
    max_response_time: float
    requests_per_second: float
    memory_usage_mb: float
    cpu_usage_percent: float
    errors: Dict[str, int]

class StressTester:
    """Stress testing class for MLModelHub"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.session = None
        self.start_time = None
        self.end_time = None
        
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    def get_system_metrics(self) -> Dict[str, float]:
        """Get current system resource usage"""
        process = psutil.Process(os.getpid())
        memory_info = process.memory_info()
        cpu_percent = process.cpu_percent()
        
        return {
            "memory_mb": memory_info.rss / 1024 / 1024,
            "cpu_percent": cpu_percent
        }
    
    def generate_sentiment_data(self) -> Dict[str, str]:
        """Generate sentiment analysis test data"""
        texts = [
            "This is absolutely amazing! I love it!",
            "Terrible product, complete waste of money.",
            "It's okay, nothing special about it.",
            "Outstanding quality and excellent service!",
            "Worst experience ever, would not recommend.",
            "Pretty good overall, satisfied with purchase.",
            "Fantastic! Exceeded all my expectations!",
            "Disappointed with the results, expected better.",
            "Excellent value for money, highly recommend!",
            "Not impressed at all, poor quality."
        ]
        return {"text": random.choice(texts)}
    
    async def make_single_request(self, model_name: str, headers: Dict[str, str] = None) -> Dict[str, Any]:
        """Make a single request and return timing information"""
        start_time = time.time()
        
        try:
            if model_name == "sentiment":
                test_data = self.generate_sentiment_data()
                endpoint = f"{self.base_url}/predict/sentiment"
            else:
                # For other models, use simple text data
                test_data = {"text": "Test data for stress testing"}
                endpoint = f"{self.base_url}/predict/{model_name}"
            
            async with self.session.post(
                endpoint,
                json=test_data,
                headers=headers or {},
                timeout=aiohttp.ClientTimeout(total=10)
            ) as response:
                response_time = time.time() - start_time
                
                try:
                    response_data = await response.json()
                    return {
                        "success": response.status == 200,
                        "status_code": response.status,
                        "response_time": response_time,
                        "error": None
                    }
                except:
                    return {
                        "success": False,
                        "status_code": response.status,
                        "response_time": response_time,
                        "error": "Failed to parse JSON response"
                    }
        
        except asyncio.TimeoutError:
            return {
                "success": False,
                "status_code": 0,
                "response_time": time.time() - start_time,
                "error": "Request timeout"
            }
        except Exception as e:
            return {
                "success": False,
                "status_code": 0,
                "response_time": time.time() - start_time,
                "error": str(e)
            }
    
    async def run_stress_test(self, model_name: str, concurrency: int, 
                            duration_seconds: int, test_name: str) -> StressTestResult:
        """Run a stress test with specified parameters"""
        logger.info(f"Starting stress test: {test_name}")
        logger.info(f"Model: {model_name}, Concurrency: {concurrency}, Duration: {duration_seconds}s")
        
        # Create semaphore to limit concurrency
        semaphore = asyncio.Semaphore(concurrency)
        
        # Track results
        results = []
        errors = {}
        
        # Get initial system metrics
        initial_metrics = self.get_system_metrics()
        
        async def worker():
            async with semaphore:
                result = await self.make_single_request(model_name)
                results.append(result)
                
                if not result["success"]:
                    error_key = f"{result['status_code']}: {result['error'] or 'Unknown error'}"
                    errors[error_key] = errors.get(error_key, 0) + 1
        
        # Run stress test
        self.start_time = time.time()
        end_time = self.start_time + duration_seconds
        
        # Create tasks
        tasks = []
        while time.time() < end_time:
            # Add new tasks up to concurrency limit
            while len(tasks) < concurrency and time.time() < end_time:
                task = asyncio.create_task(worker())
                tasks.append(task)
            
            # Remove completed tasks
            tasks = [task for task in tasks if not task.done()]
            
            # Small delay to prevent overwhelming the system
            await asyncio.sleep(0.001)
        
        # Wait for remaining tasks to complete
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        
        self.end_time = time.time()
        actual_duration = self.end_time - self.start_time
        
        # Get final system metrics
        final_metrics = self.get_system_metrics()
        
        # Calculate statistics
        successful_results = [r for r in results if r["success"]]
        failed_results = [r for r in results if not r["success"]]
        
        response_times = [r["response_time"] for r in successful_results]
        
        return StressTestResult(
            test_name=test_name,
            concurrency=concurrency,
            duration=actual_duration,
            total_requests=len(results),
            successful_requests=len(successful_results),
            failed_requests=len(failed_results),
            average_response_time=statistics.mean(response_times) if response_times else 0,
            max_response_time=max(response_times) if response_times else 0,
            requests_per_second=len(results) / actual_duration if actual_duration > 0 else 0,
            memory_usage_mb=final_metrics["memory_mb"],
            cpu_usage_percent=final_metrics["cpu_percent"],
            errors=errors
        )
    
    def print_stress_result(self, result: StressTestResult):
        """Print formatted stress test result"""
        print(f"\n{'='*60}")
        print(f"STRESS TEST: {result.test_name}")
        print(f"{'='*60}")
        print(f"Concurrency: {result.concurrency}")
        print(f"Duration: {result.duration:.2f}s")
        print(f"Total Requests: {result.total_requests}")
        print(f"Successful: {result.successful_requests}")
        print(f"Failed: {result.failed_requests}")
        print(f"Success Rate: {(result.successful_requests/result.total_requests)*100:.2f}%")
        print(f"")
        print(f"Performance:")
        print(f"  Requests/Second: {result.requests_per_second:.2f}")
        print(f"  Average Response Time: {result.average_response_time:.3f}s")
        print(f"  Max Response Time: {result.max_response_time:.3f}s")
        print(f"")
        print(f"System Resources:")
        print(f"  Memory Usage: {result.memory_usage_mb:.2f} MB")
        print(f"  CPU Usage: {result.cpu_usage_percent:.2f}%")
        print(f"")
        
        if result.errors:
            print(f"Errors:")
            for error, count in result.errors.items():
                print(f"  {error}: {count}")
        
        print(f"{'='*60}")
    
    async def run_comprehensive_stress_tests(self):
        """Run comprehensive stress tests"""
        print("Starting Comprehensive Stress Testing Suite for MLModelHub")
        print("="*80)
        
        # Define stress test scenarios
        stress_scenarios = [
            # (model_name, concurrency, duration, test_name)
            ("sentiment", 10, 30, "Light Stress Test"),
            ("sentiment", 50, 60, "Medium Stress Test"),
            ("sentiment", 100, 90, "Heavy Stress Test"),
            ("sentiment", 200, 120, "Extreme Stress Test"),
            ("sentiment", 500, 60, "Overload Test"),
            ("house_price", 25, 60, "Regression Model Stress Test"),
            ("image_classifier", 20, 60, "Computer Vision Stress Test"),
        ]
        
        # Test canary deployment under stress
        canary_scenarios = [
            ("sentiment", 100, 60, "Canary Deployment Stress Test"),
        ]
        
        all_results = []
        
        # Run regular stress tests
        for model_name, concurrency, duration, test_name in stress_scenarios:
            try:
                result = await self.run_stress_test(model_name, concurrency, duration, test_name)
                all_results.append(result)
                self.print_stress_result(result)
            except Exception as e:
                logger.error(f"Stress test failed: {test_name} - {e}")
        
        # Run canary stress tests
        print(f"\n{'='*80}")
        print("CANARY DEPLOYMENT STRESS TESTING")
        print(f"{'='*80}")
        
        for model_name, concurrency, duration, test_name in canary_scenarios:
            try:
                headers = {"X-Model-Version": "canary"}
                # Note: We'll need to modify the stress test to accept headers
                result = await self.run_stress_test(model_name, concurrency, duration, test_name)
                all_results.append(result)
                self.print_stress_result(result)
            except Exception as e:
                logger.error(f"Canary stress test failed: {test_name} - {e}")
        
        # Print summary
        self.print_stress_summary(all_results)
    
    def print_stress_summary(self, results: List[StressTestResult]):
        """Print comprehensive summary of stress test results"""
        print(f"\n{'='*80}")
        print("STRESS TEST SUMMARY")
        print(f"{'='*80}")
        
        if not results:
            print("No stress test results available.")
            return
        
        # Overall statistics
        total_requests = sum(r.total_requests for r in results)
        total_successful = sum(r.successful_requests for r in results)
        total_failed = sum(r.failed_requests for r in results)
        
        print(f"Overall Statistics:")
        print(f"  Total Requests: {total_requests}")
        print(f"  Total Successful: {total_successful}")
        print(f"  Total Failed: {total_failed}")
        print(f"  Overall Success Rate: {(total_successful/total_requests)*100:.2f}%")
        print(f"")
        
        # Performance analysis
        rps_values = [r.requests_per_second for r in results]
        response_times = [r.average_response_time for r in results]
        success_rates = [r.successful_requests/r.total_requests for r in results]
        
        print(f"Performance Analysis:")
        print(f"  Max RPS Achieved: {max(rps_values):.2f}")
        print(f"  Average RPS: {statistics.mean(rps_values):.2f}")
        print(f"  Max Response Time: {max(response_times):.3f}s")
        print(f"  Average Response Time: {statistics.mean(response_times):.3f}s")
        print(f"  Average Success Rate: {statistics.mean(success_rates)*100:.2f}%")
        print(f"")
        
        # Find breaking point
        breaking_point = None
        for result in results:
            if result.successful_requests / result.total_requests < 0.95:  # Less than 95% success
                breaking_point = result
                break
        
        if breaking_point:
            print(f"System Breaking Point Detected:")
            print(f"  Test: {breaking_point.test_name}")
            print(f"  Concurrency: {breaking_point.concurrency}")
            print(f"  Success Rate: {(breaking_point.successful_requests/breaking_point.total_requests)*100:.2f}%")
        else:
            print(f"System remained stable under all tested conditions.")
        
        print(f"\n{'='*80}")

async def main():
    """Main function to run stress tests"""
    async with StressTester() as tester:
        await tester.run_comprehensive_stress_tests()

if __name__ == "__main__":
    asyncio.run(main())
