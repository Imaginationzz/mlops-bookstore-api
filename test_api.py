import requests

BASE_URL = "http://localhost:8000"

# Test 1: Health check
response = requests.get(f"{BASE_URL}/health")
print("Health:", response.json())

# Test 2: Make prediction
prediction_data = {
    "arab_population_pct": 8.1,
    "author_popularity": 0.92,
    "book_price": 22.99,
    "reading_level": 0.70,
    "is_winter": 1,
    "is_ramadan": 0
}

response = requests.post(f"{BASE_URL}/predict", json=prediction_data)
print("Prediction:", response.json())