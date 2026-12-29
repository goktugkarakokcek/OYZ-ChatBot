import io

import speech_recognition as sr
import streamlit as st
import torch
from gtts import gTTS
from transformers import AutoModelForCausalLM, AutoTokenizer

# Uygulama genelinde kullanılan sabit ayarlar
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_HISTORY_MESSAGES = 4  # RAM ve CPU süresini korumak için kayan pencere (son 4 mesaj)
MAX_NEW_TOKENS = 200  # Yanıt uzunluğu üst sınırı (10-30 sn CPU yanıt süresi için)
SYSTEM_PROMPT = (
    "Sen Türkçe konuşan, kısa, net ve anlaşılır cevaplar veren yardımcı bir yapay zeka asistanısın."
)

st.set_page_config(page_title="Türkçe AI Sohbet", page_icon="🤖", layout="centered")


@st.cache_resource(show_spinner="Yapay zeka modeli belleğe yükleniyor...")
def load_model():
    """Modeli ve tokenizer'ı tek seferde CPU belleğine yükler."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32,
        device_map="cpu",
    )
    model.eval()
    return tokenizer, model


def generate_reply(tokenizer, model, messages):
    """Son 4 mesajı kullanarak Qwen2.5 modelinden Türkçe yanıt üretir."""
    # Sohbet geçmişini son 4 mesajla kırp ve sadece role/content alanlarını al
    recent_messages = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in messages[-MAX_HISTORY_MESSAGES:]
    ]
    chat_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + recent_messages

    # Modelin beklediği sohbet şablonunu (chat template) uygula
    prompt_text = tokenizer.apply_chat_template(
        chat_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt")

    # Gradyan hesaplamayı kapatarak RAM kullanımını minimumda tut
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Sadece modelin yeni ürettiği token'ları metne çevir
    new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def speech_to_text(audio_bytes):
    """Bellekteki WAV ses verisini diske yazmadan Türkçe metne çevirir."""
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio_data = recognizer.record(source)
        return recognizer.recognize_google(audio_data, language="tr-TR")
    except sr.UnknownValueError:
        st.warning("Ses anlaşılamadı. Lütfen daha net konuşarak tekrar deneyin.")
    except sr.RequestError:
        st.warning("Google ses tanıma servisine ulaşılamadı. İnternet bağlantısını kontrol edin.")
    except Exception:
        st.warning("Ses dosyası işlenemedi. Lütfen geçerli bir .wav dosyası kullanın.")
    return None


def text_to_speech(text):
    """Asistanın metin cevabını bellekte MP3 ses verisine dönüştürür."""
    try:
        mp3_buffer = io.BytesIO()
        gTTS(text=text, lang="tr").write_to_fp(mp3_buffer)
        mp3_buffer.seek(0)
        return mp3_buffer.read()
    except Exception:
        st.warning("Sesli yanıt (TTS) oluşturulamadı, sadece metin gösteriliyor.")
        return None


# Oturum durumunu (sohbet geçmişi ve işlenen ses kimlikleri) başlat
if "messages" not in st.session_state:
    st.session_state.messages = []
if "processed_audio_ids" not in st.session_state:
    st.session_state.processed_audio_ids = set()

# Sol menü (Sidebar): Ayarlar ve sohbet temizleme
with st.sidebar:
    st.header("Ayarlar")
    tts_enabled = st.checkbox("Cevapları Sesli Oku (TTS)", value=True)
    if st.button("Sohbeti Temizle", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Ana başlık ve modelin önbellekten yüklenmesi
st.title("🤖 Türkçe AI Sohbet Asistanı")
tokenizer, model = load_model()

# Sesli girdi alanı: Mikrofon (ana girdi) ve .wav dosyası (yedek girdi)
mic_audio = st.audio_input("Mikrofonla sor")
uploaded_audio = st.file_uploader("Veya ses dosyası yükle (.wav)", type=["wav"])

user_prompt = None

# Yeni bir mikrofon kaydı veya yüklenen ses dosyası varsa metne çevir
for audio_file in (mic_audio, uploaded_audio):
    if audio_file is not None and audio_file.file_id not in st.session_state.processed_audio_ids:
        st.session_state.processed_audio_ids.add(audio_file.file_id)
        with st.spinner("Ses metne dönüştürülüyor..."):
            user_prompt = speech_to_text(audio_file.getvalue())
        break

# Yazılı sohbet girdisi (ekranın altında sabit durur)
text_prompt = st.chat_input("Mesajınızı yazın...")
if text_prompt:
    user_prompt = text_prompt

st.divider()

# Önceki sohbet mesajlarını ekranda göster
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("audio"):
            st.audio(msg["audio"], format="audio/mp3")

# Yeni kullanıcı girdisi geldiyse LLM'den cevap al ve ekrana bas
if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Yanıt üretiliyor..."):
            reply_text = generate_reply(tokenizer, model, st.session_state.messages)
        st.markdown(reply_text)

        # TTS açıksa cevabı bellekte MP3'e çevirip hemen altında oynatıcıyı göster
        reply_audio = None
        if tts_enabled and reply_text:
            with st.spinner("Sesli yanıt hazırlanıyor..."):
                reply_audio = text_to_speech(reply_text)
            if reply_audio:
                st.audio(reply_audio, format="audio/mp3")

    st.session_state.messages.append(
        {"role": "assistant", "content": reply_text, "audio": reply_audio}
    )
