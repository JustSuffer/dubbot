# ==============================================================================
# Dubbot AI - 100% Free Cloud Deployment Dockerfile (Hugging Face Spaces)
# Runs completely on free 16GB CPU tier with Zero Cloud API costs.
# ==============================================================================

FROM python:3.10-slim

# Prevent interactive prompts & buffer stdout
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=7860

# Install system dependencies (FFmpeg, Audio libs, build tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    git \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set up standard Hugging Face non-root user (UID 1000)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH
WORKDIR $HOME/app

# Install lightweight PyTorch CPU build (saves ~4GB container size)
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install project Python requirements
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source files
COPY --chown=user . .

# Ensure upload/output directories exist with proper write permissions
RUN mkdir -p web_uploads web_outputs && chmod 777 web_uploads web_outputs

# Hugging Face Spaces standard port
EXPOSE 7860

# Launch web studio with CPU mode and fast 'tiny' Whisper model
CMD ["python", "run_web.py", "--host", "0.0.0.0", "--port", "7860", "--device", "cpu", "--whisper_model", "tiny", "--no-browser"]
