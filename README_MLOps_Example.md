# MLOps Example: End-to-End ML Model Deployment

A real, production-ready example showing how to:
1. **Train** an ML model
2. **Serve** it with REST API (FastAPI)
3. **Deploy** with Docker

## Project Structure

```
mlops-example/
├── train.py              # Train the ML model
├── app.py               # FastAPI application (REST API)
├── Dockerfile           # Container configuration
├── requirements.txt     # Python dependencies
├── model.pkl           # Trained model (generated)
├── feature_info.json   # Feature metadata (generated)
└── README.md           # This file
```

## What This Example Does

- **Model**: Random Forest classifier for Iris flower classification
- **Input**: 4 flower measurements (sepal length, sepal width, petal length, petal width)
- **Output**: Flower type (setosa, versicolor, virginica) with confidence

### Real-world analogy:
Instead of iris flowers, imagine:
- Input: User behavior metrics
- Output: Churn prediction
- Deployment: Docker container serving predictions 24/7

---

## Option 1: Run Locally (Without Docker)

### Prerequisites
- Python 3.9+
- pip package manager

### Step 1: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Train the model
```bash
python train.py
```

**Output:**
```
============================================================
MLOps Example: Training ML Model
============================================================

[1/5] Loading dataset...
Dataset loaded: 150 samples, 4 features
Classes: ['setosa' 'versicolor' 'virginica']

[2/5] Splitting data into train/test...
Training set: 120 samples
Test set: 30 samples

[3/5] Training Random Forest model...
✓ Model trained successfully

[4/5] Evaluating model...
Test Accuracy: 1.0000 (100.00%)

Classification Report:
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        10
  versicolor       1.00      1.00      1.00        10
   virginica       1.00      1.00      1.00        10

[5/5] Saving model...
✓ Model saved to: model.pkl

============================================================
✓ Training complete! Model ready for deployment
============================================================
```

**What happened:**
- ✅ Loaded iris dataset (150 flower samples)
- ✅ Split into 80% training, 20% testing
- ✅ Trained Random Forest with 100 trees
- ✅ Achieved 100% accuracy on test set
- ✅ Saved model to `model.pkl`

### Step 3: Start the API server
```bash
python app.py
```

**Output:**
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete
```

### Step 4: Test the API

Open a new terminal window and test endpoints:

```bash
# Health check
curl http://localhost:8000/health

# Get model info
curl http://localhost:8000/info

# Make a prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

**Response:**
```json
{
  "predicted_class": "setosa",
  "predicted_class_index": 0,
  "confidence": 1.0,
  "all_predictions": {
    "setosa": 1.0,
    "versicolor": 0.0,
    "virginica": 0.0
  }
}
```

### Step 5: Interactive API docs
Visit: **http://localhost:8000/docs**

You'll see:
- ✅ All endpoints documented
- ✅ Test interface to make requests
- ✅ Example requests/responses
- ✅ Request validation

---

## Option 2: Run with Docker (The MLOps Way!)

### Prerequisites
- Docker Desktop installed
- Docker running

### Step 1: Build Docker image

```bash
docker build -t iris-model:1.0 .
```

**What happens:**
```
[+] Building 45.2s (12/12) FINISHED
 => [internal] load build context
 => [builder 1/4] FROM python:3.11-slim
 => [builder 2/4] WORKDIR /app
 => [builder 3/4] COPY requirements.txt .
 => [builder 4/4] RUN pip install... && python train.py
   [1/5] Loading dataset...
   [3/5] Training Random Forest model...
   ✓ Model trained successfully
 => [stage-2 1/6] FROM python:3.11-slim
 => [stage-2 2/6] WORKDIR /app
 ...
 => => naming to docker.io/library/iris-model:1.0
```

**Key points:**
- ✅ Uses multi-stage build (smaller final image)
- ✅ Training happens at build time
- ✅ Model is included in the image
- ✅ Final image ~500MB

### Step 2: Check image was created

```bash
docker images | grep iris-model
```

**Output:**
```
iris-model          1.0         abc123def456   2 minutes ago   523MB
```

### Step 3: Run container

```bash
docker run -p 8000:8000 iris-model:1.0
```

**Output:**
```
INFO:     Started server process [1]
INFO:     Waiting for application startup.
INFO:     Application startup complete
INFO:     Uvicorn running on http://0.0.0.0:8000
```

### Step 4: Test the containerized API

In another terminal:

```bash
# Health check
curl http://localhost:8000/health

# Make prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

**Same response as before!** ✓

### Step 5: Stop container

```bash
# Find container ID
docker ps

# Stop it
docker stop <container_id>
```

---

## Option 3: Push to Docker Hub (Simulate production deployment)

### Prerequisites
- Docker Hub account (free: https://hub.docker.com)

### Step 1: Login to Docker Hub

```bash
docker login
# Enter username and password
```

### Step 2: Tag image with your username

```bash
docker tag iris-model:1.0 <your_username>/iris-model:1.0
```

### Step 3: Push to Docker Hub

```bash
docker push <your_username>/iris-model:1.0
```

**Output:**
```
The push refers to repository [docker.io/username/iris-model]
abc123def456: Pushed
def456ghi789: Pushed
...
1.0: digest: sha256:abc123... size: 3256
```

### Step 4: Anyone can now run your model!

```bash
# Someone else can pull and run your image
docker run -p 8000:8000 <your_username>/iris-model:1.0
```

**This is how MLOps teams share models in production!** 🚀

---

## Understanding Each Component

### `train.py` - Training Pipeline
```python
# 1. Load data
iris = load_iris()

# 2. Train model
model.fit(X_train, y_train)

# 3. Save for deployment
joblib.dump(model, "model.pkl")
```

**Why this matters:**
- Reproducible training
- Can retrain anytime
- Model saved as artifact

### `app.py` - REST API Server
```python
# Load trained model
model = joblib.load("model.pkl")

# Create API endpoint
@app.post("/predict")
async def predict(request):
    return model.predict(request.features)
```

**Why this matters:**
- Any application can call this API
- HTTP requests/responses
- Stateless (can scale horizontally)

### `Dockerfile` - Containerization
```dockerfile
# Multi-stage build
FROM python:3.11-slim as builder
RUN python train.py  # Training happens here

FROM python:3.11-slim
COPY --from=builder model.pkl  # Use trained model
CMD ["python", "app.py"]  # Run API
```

**Why this matters:**
- Reproducible environment
- Works anywhere (laptop, cloud, K8s)
- Easy to scale and version

---

## Making Predictions: Real Examples

### Example 1: Setosa flower
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

**Response:** `setosa` (100% confidence)

### Example 2: Versicolor flower
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.9, 3.0, 4.2, 1.5]}'
```

**Response:** `versicolor` (98% confidence)

### Example 3: Virginica flower
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [6.3, 3.3, 6.0, 2.5]}'
```

**Response:** `virginica` (99% confidence)

---

## MLOps Concepts Demonstrated

### 1. **Reproducibility**
- Training script produces same model every run
- Dockerfile ensures same environment

### 2. **Versioning**
```bash
docker build -t iris-model:1.0 .   # Version 1.0
docker build -t iris-model:2.0 .   # Version 2.0 (with improved algorithm)
```

### 3. **Scalability**
```bash
# Run 3 instances on port 8001, 8002, 8003
docker run -p 8001:8000 iris-model:1.0
docker run -p 8002:8000 iris-model:1.0
docker run -p 8003:8000 iris-model:1.0

# Load balancer routes requests to all 3
```

### 4. **Monitoring**
```python
# Health check endpoint
@app.get("/health")
def health():
    return {"status": "healthy"}
```

### 5. **API Documentation**
- Automatic Swagger docs at `/docs`
- Request/response examples
- Type validation

---

## Common Modifications (Learn by doing!)

### Modification 1: Add logging
```python
import logging
logger = logging.getLogger(__name__)
logger.info(f"Prediction: {predicted_class}")
```

### Modification 2: Add database
```python
# Store predictions in database
db.predictions.insert({
    "input": request.features,
    "output": predicted_class,
    "timestamp": datetime.now()
})
```

### Modification 3: Batch predictions
```python
@app.post("/predict-batch")
async def predict_batch(batch: List[PredictionRequest]):
    predictions = [predict(r) for r in batch]
    return predictions
```

### Modification 4: Model versioning
```python
# Load different model versions
model_v1 = joblib.load("model_v1.pkl")
model_v2 = joblib.load("model_v2.pkl")

@app.post("/predict")
async def predict(request, version: str = "v2"):
    model = model_v1 if version == "v1" else model_v2
    return model.predict(request.features)
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named 'sklearn'` | Run `pip install -r requirements.txt` |
| `Port 8000 already in use` | Use different port: `python -m uvicorn app:app --port 8001` |
| `Docker build fails` | Ensure Docker Desktop is running, check internet connection |
| `Model file not found` | Run `python train.py` first to generate `model.pkl` |
| `Permission denied (Docker)` | On Linux: `sudo docker ...` or add user to docker group |

---

## Next Steps: Make It Production-Ready

1. **Add unit tests**
   ```python
   def test_prediction():
       response = predict(PredictionRequest(features=[5.1, 3.5, 1.4, 0.2]))
       assert response.predicted_class == "setosa"
   ```

2. **Add CI/CD** (GitHub Actions)
   ```yaml
   - Test the code
   - Train the model
   - Build Docker image
   - Push to Docker Hub
   ```

3. **Deploy to Kubernetes**
   ```yaml
   apiVersion: apps/v1
   kind: Deployment
   metadata:
     name: iris-model
   spec:
     replicas: 3
     template:
       spec:
         containers:
         - image: username/iris-model:1.0
           ports:
           - containerPort: 8000
   ```

4. **Add monitoring**
   ```python
   from prometheus_client import Counter
   predictions_made = Counter('predictions_total', 'Total predictions')
   ```

---

## Learning Outcomes

After completing this example, you understand:

✅ How ML models are trained and saved  
✅ How to serve models with REST API  
✅ What Docker does and why it matters  
✅ How to package applications reproducibly  
✅ Real MLOps workflow  
✅ How to scale from 1 to many instances  
✅ How production ML systems work  

---

## Your GitHub Portfolio

Push this to GitHub:

```bash
git init
git add .
git commit -m "MLOps Example: End-to-end ML deployment"
git push origin main
```

**In interviews, you can show this and say:**

"I built a complete MLOps pipeline:
- Trained a Random Forest model
- Created REST API with FastAPI
- Containerized with Docker
- Can be deployed to Kubernetes"

**That's MLOps!** 🚀

---

## Key Takeaways

| Component | What it does | Why it matters |
|-----------|-------------|---|
| `train.py` | Trains ML model | Reproducible training |
| `app.py` | Serves model as API | Applications consume predictions |
| `Dockerfile` | Packages everything | Runs anywhere |
| Docker image | Containerized app | Easy deployment, versioning, scaling |

---

## Questions?

**How to test locally:**
1. `pip install -r requirements.txt`
2. `python train.py`
3. `python app.py`
4. Visit `http://localhost:8000/docs`

**How to test with Docker:**
1. `docker build -t iris-model:1.0 .`
2. `docker run -p 8000:8000 iris-model:1.0`
3. Visit `http://localhost:8000/docs`

---

**You now understand real MLOps!** Start building. 🚀
