import requests
import json

# Test the ML model with a "sadness" emotion scenario
url = "http://localhost:5010/predict_diet"

payload = {
    "activity": 1,    # Light activity
    "goal": 0,        # Weight Loss
    "diet": 0,        # Veg
    "cuisine": 1,     # Has cuisine preference
    "condition": 0,   # No conditions
    "emotion": 2,     # Sadness
    "protein": 0,
    "veg": 1,
    "fruit": 0,
    "carb": 0
}

print(f"🧪 Testing ML prediction with: {json.dumps(payload, indent=2)}")

try:
    response = requests.post(url, json=payload)
    result = response.json()
    print(f"\n✅ Response ({response.status_code}):")
    print(json.dumps(result, indent=2))
except Exception as e:
    print(f"\n❌ Error: {e}")
    print("Make sure the ML service is running: python app.py")
