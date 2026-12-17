FROM python:3.13-slim

# OpenCV runtime libs (video decode + headless rendering)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 ffmpeg && rm -rf /var/lib/apt/lists/*

# Run as an unprivileged user
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    YOLO_CONFIG_DIR=/home/user/.config/Ultralytics PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Bake weights into the image: no download on cold start, and the weights
# hash (= model_version in every audit record) is fixed per image build.
RUN python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')" && ls -la yolo11n.pt
ENV MODEL_NAME=/home/user/app/yolo11n.pt

COPY --chown=user app ./app

# Cloud Run injects $PORT (8080); default to 7860 when run locally.
ENV PORT=7860
EXPOSE 7860
CMD exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1
