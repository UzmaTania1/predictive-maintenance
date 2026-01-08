"""
=============================================================================
WEEK 4: API TESTING
Simple test script for the Predictive Maintenance API
=============================================================================

BEFORE RUNNING:
    1. Make sure week4_deployment.py is running in another terminal
    2. Install requests: pip install requests

TO RUN:
    python test_api.py
"""

print("=" * 60)
print("    API TEST SCRIPT")
print("=" * 60)

# Check requests package
try:
    import requests
    print("[OK] requests package installed")
except ImportError:
    print("[X] requests NOT installed!")
    print("  Run: pip install requests")
    exit(1)

import json
from datetime import datetime

# API URL
API_URL = "http://localhost:5000"

def print_response(response):
    """Pretty print response"""
    print(f"  Status: {response.status_code}")
    try:
        data = response.json()
        print(f"  Response: {json.dumps(data, indent=4)}")
        return data
    except:
        print(f"  Response: {response.text}")
        return None

# =============================================================================
# TEST 1: Health Check
# =============================================================================
print("\n" + "-" * 60)
print("TEST 1: Health Check")
print("-" * 60)
print(f"  GET {API_URL}/health")

try:
    response = requests.get(f"{API_URL}/health", timeout=5)
    data = print_response(response)
    
    if response.status_code == 200:
        print("  [OK] PASSED - Server is running")
    else:
        print("  [X] FAILED")
        
except requests.exceptions.ConnectionError:
    print("  [X] FAILED - Cannot connect to server!")
    print("\n  Make sure week4_deployment.py is running:")
    print("    1. Open a new terminal")
    print("    2. Run: python week4_deployment.py")
    print("    3. Then run this test again")
    exit(1)

# =============================================================================
# TEST 2: Model Info
# =============================================================================
print("\n" + "-" * 60)
print("TEST 2: Model Information")
print("-" * 60)
print(f"  GET {API_URL}/model/info")

response = requests.get(f"{API_URL}/model/info", timeout=5)
data = print_response(response)

if response.status_code == 200:
    print(f"  [OK] PASSED - Model: {data.get('model_name', 'Unknown')}")
else:
    print("  [!] Model not loaded - run week3_modeling.py first")

# =============================================================================
# TEST 3: Normal Equipment Prediction
# =============================================================================
print("\n" + "-" * 60)
print("TEST 3: Normal Equipment Prediction")
print("-" * 60)

normal_data = {
    "temperature": 65.0,
    "vibration": 0.5,
    "pressure": 100.0
}
print(f"  POST {API_URL}/predict")
print(f"  Data: {normal_data}")

response = requests.post(
    f"{API_URL}/predict",
    json=normal_data,
    headers={'Content-Type': 'application/json'},
    timeout=10
)
data = print_response(response)

if response.status_code == 200:
    print(f"  [OK] PASSED - Risk: {data.get('risk_level')} {data.get('risk_icon', '')}")
else:
    print("  [X] FAILED")

# =============================================================================
# TEST 4: Degraded Equipment Prediction
# =============================================================================
print("\n" + "-" * 60)
print("TEST 4: Degraded Equipment Prediction")
print("-" * 60)

degraded_data = {
    "temperature": 85.0,
    "vibration": 2.5,
    "pressure": 80.0
}
print(f"  POST {API_URL}/predict")
print(f"  Data: {degraded_data}")

response = requests.post(
    f"{API_URL}/predict",
    json=degraded_data,
    headers={'Content-Type': 'application/json'},
    timeout=10
)
data = print_response(response)

if response.status_code == 200:
    print(f"  [OK] PASSED - Risk: {data.get('risk_level')} {data.get('risk_icon', '')}")
else:
    print("  [X] FAILED")

# =============================================================================
# TEST 5: Critical Equipment Prediction
# =============================================================================
print("\n" + "-" * 60)
print("TEST 5: Critical Equipment Prediction")
print("-" * 60)

critical_data = {
    "temperature": 95.0,
    "vibration": 3.5,
    "pressure": 70.0
}
print(f"  POST {API_URL}/predict")
print(f"  Data: {critical_data}")

response = requests.post(
    f"{API_URL}/predict",
    json=critical_data,
    headers={'Content-Type': 'application/json'},
    timeout=10
)
data = print_response(response)

if response.status_code == 200:
    print(f"  [OK] PASSED - Risk: {data.get('risk_level')} {data.get('risk_icon', '')}")
else:
    print("  [X] FAILED")

# =============================================================================
# SUMMARY
# =============================================================================
print("\n" + "=" * 60)
print("    TEST SUMMARY")
print("=" * 60)
print("""
  All basic tests completed!
  
  Risk Levels Explained:
    [GREEN]  LOW    - Equipment operating normally
    [YELLOW] MEDIUM - Schedule inspection within 48 hours
    [RED]    HIGH   - Immediate inspection required!
  
  You can also test manually with curl:
    curl http://localhost:5000/health
    
    curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d "{\\"temperature\\": 75, \\"vibration\\": 1.2, \\"pressure\\": 95}"
""")
print("=" * 60)
