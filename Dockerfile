# Multi-stage build for smaller final image
# Stage 1: Build stage (if needed for compilation)
FROM python:3.11-slim as builder

WORKDIR /app

# Copy requirements
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Stage 2: Runtime stage (actual image users run)
FROM python:3.11-slim

WORKDIR /app

# Copy only runtime dependencies (skip dev tools)
RUN pip install --no-cache-dir fastapi uvicorn scikit-learn joblib pandas numpy

# Copy your files
COPY bookstore_model.pkl .
COPY app.py .

# Expose port 8000 (tell Docker this container uses port 8000)
EXPOSE 8000

# Health check (Docker can check if container is healthy)
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD python -c "import requests; requests.get('http://localhost:8000/health')" || exit 1

# Command to run when container starts
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]