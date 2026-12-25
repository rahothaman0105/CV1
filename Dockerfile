FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY api.py detector.py weights.py ./
COPY model/parts/ model/parts/
COPY model/sha256.txt model/sha256.txt
RUN python weights.py
ENV OPENCV_IO_MAX_IMAGE_PIXELS=16000000
CMD ["uvicorn","api:app","--host","0.0.0.0","--port","8000"]
