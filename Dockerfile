# 1. Aşama (Builder): En güncel llama-cpp-python paketini glibc + taşınabilir AVX2/FMA ile derle
FROM python:3.11-slim AS builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*

ENV CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON" \
    CMAKE_GENERATOR="Ninja"

RUN pip wheel --no-cache-dir --wheel-dir=/wheels llama-cpp-python

# 2. Aşama (Model): Gemma 3 4B GGUF modelini ayrı önbellekli katmanda indir
FROM python:3.11-slim AS model

RUN pip install --no-cache-dir huggingface_hub \
    && python -c "from huggingface_hub import hf_hub_download; \
        hf_hub_download( \
            repo_id='unsloth/gemma-3-4b-it-GGUF', \
            filename='gemma-3-4b-it-Q4_K_M.gguf', \
            local_dir='/models' \
        )"

# 3. Aşama (Final): Hafif çalışma imajı (derleme araçları olmadan)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/models/gemma-3-4b-it-Q4_K_M.gguf

WORKDIR /app

# FLAC (Google STT için) ve libgomp1 (llama.cpp OpenMP CPU paralelliği için) kur
RUN apt-get update \
    && apt-get install -y --no-install-recommends flac libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Önce bağımlılıkları ve derlenmiş llama-cpp-python wheel'ini kur
COPY requirements.txt .
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links=/wheels llama-cpp-python \
    && rm -rf /wheels \
    && pip install --no-cache-dir -r requirements.txt

# İndirilen GGUF modelini, tema ayarlarını ve uygulama kodunu imaja ekle
COPY --from=model /models/gemma-3-4b-it-Q4_K_M.gguf /app/models/gemma-3-4b-it-Q4_K_M.gguf
COPY .streamlit .streamlit
COPY app.py .

# Streamlit varsayılan portu
EXPOSE 8501

# Uygulamayı konteyner dışından erişilebilir şekilde başlat
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.enableCORS=false", "--server.enableXsrfProtection=false"]
