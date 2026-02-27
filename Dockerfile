# =====================================
# Base Image (TensorFlow Compatible)
# =====================================
FROM python:3.11-slim

# Prevent cache + faster logs
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Streamlit settings
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0

# =====================================
# System dependencies (needed for TF + PIL)
# =====================================
RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# =====================================
# Working directory
# =====================================
WORKDIR /app

# =====================================
# Install dependencies first (cache layer)
# =====================================
COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# =====================================
# Copy application files
# =====================================
COPY . .

# =====================================
# Expose Streamlit port
# =====================================
EXPOSE 8501

# =====================================
# Health check (Pro feature)
# =====================================
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# =====================================
# Start Streamlit
# =====================================
CMD ["streamlit", "run", "main.py", "--server.port=8501", "--server.address=0.0.0.0"]