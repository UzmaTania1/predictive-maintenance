"""
=============================================================================
🚀 QUICK PROJECT RUNNER
Predictive Maintenance - Run All Weeks
=============================================================================

This script helps you run the entire project step by step.
Just run this file and follow the prompts!
"""

import subprocess
import sys
import os

print("=" * 60)
print("    🚀 PREDICTIVE MAINTENANCE PROJECT")
print("=" * 60)

# Check we're in the right directory
if not os.path.exists('feature_engineered_data.csv'):
    print("\n⚠ WARNING: feature_engineered_data.csv not found!")
    print("  Make sure you're in the ML projects/ML projects folder")
    print(f"  Current folder: {os.getcwd()}")

print("""
This project has 4 weeks:
  Week 1: preprocessing.py        - Clean raw data
  Week 2: feature_engineering.py  - Create features
  Week 3: week3_modeling.py       - Train ML models
  Week 4: week4_deployment.py     - Deploy API

What would you like to do?
""")

print("=" * 60)
print("OPTIONS:")
print("=" * 60)
print("  [1] Install all required packages")
print("  [2] Run Week 3 (Train Models)")
print("  [3] Run Week 4 (Start API Server)")
print("  [4] Run API Tests")
print("  [5] Run everything (Weeks 1-3)")
print("  [0] Exit")
print("=" * 60)

choice = input("\nEnter your choice (0-5): ").strip()

if choice == '1':
    print("\n📦 Installing packages...")
    packages = [
        'pandas', 'numpy', 'matplotlib', 'seaborn', 
        'scikit-learn', 'scipy', 'Flask', 'Flask-CORS', 'requests'
    ]
    for pkg in packages:
        print(f"  Installing {pkg}...")
        subprocess.run([sys.executable, '-m', 'pip', 'install', pkg, '-q'])
    
    print("\n  Optional packages (for better models):")
    for pkg in ['xgboost', 'lightgbm', 'imbalanced-learn']:
        print(f"  Installing {pkg}...")
        subprocess.run([sys.executable, '-m', 'pip', 'install', pkg, '-q'])
    
    print("\n✓ All packages installed!")

elif choice == '2':
    print("\n🤖 Running Week 3 (Model Training)...")
    print("-" * 60)
    subprocess.run([sys.executable, 'week3_modeling.py'])

elif choice == '3':
    print("\n🌐 Starting Week 4 (API Server)...")
    print("-" * 60)
    print("  Server will start at http://localhost:5000")
    print("  Press Ctrl+C to stop")
    print("-" * 60)
    subprocess.run([sys.executable, 'week4_deployment.py'])

elif choice == '4':
    print("\n🧪 Running API Tests...")
    print("-" * 60)
    print("  Make sure week4_deployment.py is running first!")
    print("-" * 60)
    subprocess.run([sys.executable, 'test_api.py'])

elif choice == '5':
    print("\n🚀 Running complete pipeline...")
    
    if os.path.exists('preprocessing.py'):
        print("\n[1/3] Running Week 1: Preprocessing...")
        subprocess.run([sys.executable, 'preprocessing.py'])
    
    if os.path.exists('feature_engineering.py'):
        print("\n[2/3] Running Week 2: Feature Engineering...")
        subprocess.run([sys.executable, 'feature_engineering.py'])
    
    print("\n[3/3] Running Week 3: Model Training...")
    subprocess.run([sys.executable, 'week3_modeling.py'])
    
    print("\n✓ Pipeline complete!")
    print("  Now run: python week4_deployment.py")

elif choice == '0':
    print("\nGoodbye! 👋")

else:
    print("\n⚠ Invalid choice. Please enter 0-5")

print("\n" + "=" * 60)

