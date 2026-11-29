# OCR service: Tesseract 5 (Apache 2.0) with Hebrew + English, plain HTTP. Runs anywhere Docker runs.
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-osd poppler-utils curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
# tessdata_best models (Apache 2.0) for accuracy; OSD comes from the distro package.
RUN mkdir -p /opt/tessdata && cp /usr/share/tesseract-ocr/*/tessdata/osd.traineddata /opt/tessdata/ \
 && curl -fsSL -o /opt/tessdata/heb.traineddata https://github.com/tesseract-ocr/tessdata_best/raw/main/heb.traineddata \
 && (curl -fsSL -o /opt/tessdata/heb_rivok.traineddata https://huggingface.co/Rivok/tesseract-heb-rivok/resolve/main/tessdata_best/heb_rivok.traineddata || true) \
 && curl -fsSL -o /opt/tessdata/eng.traineddata https://github.com/tesseract-ocr/tessdata_best/raw/main/eng.traineddata \
 && cp /usr/share/tesseract-ocr/*/tessdata/configs -r /opt/tessdata/configs 2>/dev/null || true
ENV TESSDATA_PREFIX=/opt/tessdata OMP_THREAD_LIMIT=1 PORT=8080
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY server.py .
RUN useradd -m ocr
USER ocr
EXPOSE 8080
CMD ["python", "server.py"]
