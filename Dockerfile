# Hafif ve Python 3.11 destekli resmi taban imaj
FROM python:3.11-slim

# Python çıktılarını anlık göster, .pyc üretme ve Hugging Face önbellek yolunu sabitle
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/hf_cache

WORKDIR /app

# SpeechRecognition'ın Google STT için kullandığı FLAC aracını kur
RUN apt-get update \
    && apt-get install -y --no-install-recommends flac \
    && rm -rf /var/lib/apt/lists/*

# Önce bağımlılık listesini kopyala (kod değiştiğinde Docker önbelleğini korumak için)
COPY requirements.txt .

# RAM ve disk dostu olması için PyTorch'u GPU'suz (CPU-only) sürümle kur, sonra diğer paketleri yükle
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Model ve tokenizer'ı build aşamasında indirip imajın içine paketle (konteyner açılışında tekrar indirmesin)
RUN python -c "from transformers import AutoTokenizer, AutoModelForCausalLM; \
    model_id = 'Qwen/Qwen2.5-0.5B-Instruct'; \
    AutoTokenizer.from_pretrained(model_id); \
    AutoModelForCausalLM.from_pretrained(model_id, low_cpu_mem_usage=True)"

# Konteyner çalışırken Hugging Face'e tekrar istek atmadan doğrudan imaj içindeki önbelleği kullan
ENV HF_HUB_OFFLINE=1

# Uygulama kodunu imajın içine kopyala
COPY app.py .

# Streamlit varsayılan portu
EXPOSE 8501

# Uygulamayı konteyner dışından erişilebilir şekilde başlat
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.enableCORS=false", "--server.enableXsrfProtection=false"]
