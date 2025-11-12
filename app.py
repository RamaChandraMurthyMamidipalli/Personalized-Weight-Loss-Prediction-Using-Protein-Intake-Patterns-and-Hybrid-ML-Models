from flask import Flask, request, jsonify
from model.main_model import predict_protein_intake
from flask_cors import CORS
import numpy as np

app = Flask(__name__)
CORS(app)

# Placeholder model prediction function
# Later, we'll replace this with your main_model.py function
def predict_protein_intake(user_input):
    age = user_input.get("age", 25)
    bmi = user_input.get("bmi", 22)
    calories = user_input.get("total_calories", 2000)
    fat = user_input.get("total_fat", 60)
    carbs = user_input.get("total_carbs", 250)

    # Simple formula for demonstration — will replace with your ML output later
    predicted_protein = round((calories * 0.15 + bmi * 2 + age * 0.3) / 10, 2)
    return {
        "recommended_protein": predicted_protein,
        "recommended_foods": [
            {"food": "Chicken Breast", "quantity": 1.5},
            {"food": "Paneer", "quantity": 1.0},
            {"food": "Oats", "quantity": 0.8}
        ]
    }

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        result = predict_protein_intake(data)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)
