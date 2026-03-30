from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import os

app = Flask(__name__)
CORS(app)

# Load the trained ML model
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'moodbites_model.pkl')
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

print(f"✅ ML Model loaded from {MODEL_PATH}")
print(f"   Model type: {type(model).__name__}")

# Feature order expected by the model:
# [activity, goal, diet, cuisine, condition, emotion, protein, veg, fruit, carb]

# Strategy mapping from model output
DIET_STRATEGIES = {
    0: 'balanced',
    1: 'high-protein',
    2: 'low-carb',
    3: 'low-fat',
    4: 'high-fiber',
    5: 'comfort-food',
    6: 'energy-boost',
    7: 'anti-inflammatory'
}

CALORIE_LEVELS = {
    0: 800,
    1: 1200,
    2: 1500,
    3: 1800,
    4: 2000,
    5: 2200,
    6: 2500,
    7: 3000
}


@app.route('/predict_diet', methods=['POST'])
def predict_diet():
    """
    Accepts user profile features and returns ML-optimized diet strategy.
    
    Expected JSON body:
    {
        "activity": 0-3,      # 0=Sedentary, 1=Light, 2=Moderate, 3=Active
        "goal": 0-4,          # 0=Weight Loss, 1=Muscle Gain, 2=Maintain, 3=Healthy Eating, 4=Workout
        "diet": 0-3,          # 0=Veg, 1=Non-Veg, 2=Vegan, 3=Eggetarian
        "cuisine": 0-1,       # 0=No preference, 1=Has preference
        "condition": 0-5,     # Number of health conditions
        "emotion": 0-6,       # 0=neutral, 1=joy, 2=sadness, 3=anger, 4=fear, 5=surprise, 6=disgust
        "protein": 0-1,       # Whether protein-rich foods detected
        "veg": 0-1,           # Whether vegetables detected
        "fruit": 0-1,         # Whether fruits detected
        "carb": 0-1           # Whether carb-rich foods detected
    }
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON body provided'}), 400

        # Extract features with defaults
        features = [
            int(data.get('activity', 0)),
            int(data.get('goal', 0)),
            int(data.get('diet', 0)),
            int(data.get('cuisine', 0)),
            int(data.get('condition', 0)),
            int(data.get('emotion', 0)),
            int(data.get('protein', 0)),
            int(data.get('veg', 0)),
            int(data.get('fruit', 0)),
            int(data.get('carb', 0))
        ]

        print(f"🔮 ML Input features: {features}")

        # Make prediction
        features_array = np.array([features])
        prediction = model.predict(features_array)

        # Handle prediction output
        if hasattr(prediction[0], '__len__') and len(prediction[0]) >= 2:
            strategy_idx = int(prediction[0][0])
            calorie_idx = int(prediction[0][1])
        else:
            strategy_idx = int(prediction[0])
            calorie_idx = strategy_idx  # fallback

        diet_strategy = DIET_STRATEGIES.get(strategy_idx % len(DIET_STRATEGIES), 'balanced')
        calorie_level = CALORIE_LEVELS.get(calorie_idx % len(CALORIE_LEVELS), 1800)

        result = {
            'diet_strategy': diet_strategy,
            'calorie_level': calorie_level,
            'raw_prediction': prediction.tolist(),
            'input_features': features
        }

        print(f"✅ ML Prediction: strategy={diet_strategy}, calories={calorie_level}")
        return jsonify(result)

    except Exception as e:
        print(f"❌ ML Prediction error: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'service': 'MoodBites ML Model Service',
        'model_type': type(model).__name__
    })


@app.route('/', methods=['GET'])
def root():
    return jsonify({
        'message': 'MoodBites ML Diet Prediction Service',
        'endpoints': {
            'predict': 'POST /predict_diet',
            'health': 'GET /health'
        }
    })


if __name__ == '__main__':
    print("🚀 Starting MoodBites ML Service on port 5010...")
    app.run(host='0.0.0.0', port=5010, debug=False)
