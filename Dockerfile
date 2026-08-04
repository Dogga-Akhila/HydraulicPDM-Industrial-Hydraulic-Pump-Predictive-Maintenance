FROM python:3.10-slim

LABEL maintainer="HydraulicPDM"
LABEL description="Hydraulic Pump Predictive Maintenance System"

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Create necessary directories
RUN mkdir -p models data/raw data/processed/rhino

# Expose ports: Streamlit + FastAPI
EXPOSE 8501 8000

# Default: run Streamlit
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
