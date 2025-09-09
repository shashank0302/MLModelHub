#!/usr/bin/env python3
"""
Test Runner for MLModelHub
Provides easy commands to run different types of tests
"""

import argparse
import subprocess
import sys
import time
import requests
from typing import List

def check_service_health(base_url: str = "http://localhost:8000") -> bool:
    """Check if the MLModelHub service is running and healthy"""
    try:
        response = requests.get(f"{base_url}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

def run_command(command: List[str], description: str):
    """Run a command and handle errors"""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {' '.join(command)}")
    print(f"{'='*60}")
    
    try:
        # Use sys.executable to ensure we use the same Python interpreter
        if command[0] == "python":
            command[0] = sys.executable
        
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        print("✅ SUCCESS")
        if result.stdout:
            print("Output:")
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print("❌ FAILED")
        print(f"Error: {e}")
        if e.stdout:
            print("Output:")
            print(e.stdout)
        if e.stderr:
            print("Error Output:")
            print(e.stderr)
        return False

def run_load_tests():
    """Run load testing suite"""
    print("Starting Load Testing Suite...")
    
    # Check if service is running
    if not check_service_health():
        print("❌ MLModelHub service is not running!")
        print("Please start the service with: docker-compose up -d")
        return False
    
    print("✅ MLModelHub service is running")
    
    # Run load tests
    success = run_command(
        ["python", "tests/load_testing.py"],
        "Comprehensive Load Testing"
    )
    
    if success:
        print("\n✅ Load testing completed successfully!")
    else:
        print("\n❌ Load testing failed!")
    
    return success

def run_stress_tests():
    """Run stress testing suite"""
    print("Starting Stress Testing Suite...")
    
    # Check if service is running
    if not check_service_health():
        print("❌ MLModelHub service is not running!")
        print("Please start the service with: docker-compose up -d")
        return False
    
    print("✅ MLModelHub service is running")
    
    # Run stress tests
    success = run_command(
        ["python", "tests/stress_testing.py"],
        "Stress Testing"
    )
    
    if success:
        print("\n✅ Stress testing completed successfully!")
    else:
        print("\n❌ Stress testing failed!")
    
    return success

def run_unit_tests():
    """Run unit tests"""
    print("Starting Unit Tests...")
    
    # Check if pytest is available
    try:
        subprocess.run(["python", "-m", "pytest", "--version"], check=True, capture_output=True)
    except subprocess.CalledProcessError:
        print("❌ pytest is not installed!")
        print("Please install it with: pip install pytest")
        return False
    
    # Run unit tests
    success = run_command(
        ["python", "-m", "pytest", "tests/", "-v"],
        "Unit Tests"
    )
    
    if success:
        print("\n✅ Unit tests completed successfully!")
    else:
        print("\n❌ Unit tests failed!")
    
    return success

def run_all_tests():
    """Run all test suites"""
    print("Starting Complete Test Suite...")
    
    results = []
    
    # Run unit tests first
    print("\n1. Running Unit Tests...")
    results.append(("Unit Tests", run_unit_tests()))
    
    # Run load tests
    print("\n2. Running Load Tests...")
    results.append(("Load Tests", run_load_tests()))
    
    # Run stress tests
    print("\n3. Running Stress Tests...")
    results.append(("Stress Tests", run_stress_tests()))
    
    # Print summary
    print(f"\n{'='*60}")
    print("TEST SUITE SUMMARY")
    print(f"{'='*60}")
    
    all_passed = True
    for test_name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name}: {status}")
        if not passed:
            all_passed = False
    
    print(f"\nOverall Result: {'✅ ALL TESTS PASSED' if all_passed else '❌ SOME TESTS FAILED'}")
    
    return all_passed

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="MLModelHub Test Runner")
    parser.add_argument(
        "test_type",
        choices=["unit", "load", "stress", "all"],
        help="Type of tests to run"
    )
    parser.add_argument(
        "--wait",
        type=int,
        default=0,
        help="Wait N seconds before starting tests (useful for service startup)"
    )
    
    args = parser.parse_args()
    
    if args.wait > 0:
        print(f"Waiting {args.wait} seconds before starting tests...")
        time.sleep(args.wait)
    
    if args.test_type == "unit":
        success = run_unit_tests()
    elif args.test_type == "load":
        success = run_load_tests()
    elif args.test_type == "stress":
        success = run_stress_tests()
    elif args.test_type == "all":
        success = run_all_tests()
    
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()
