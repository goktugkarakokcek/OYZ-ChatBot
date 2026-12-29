import asyncio
import io
import os
import re
import time

import edge_tts
import speech_recognition as sr
import streamlit as st
from gtts import gTTS
from llama_cpp import Llama

# Uygulama genelinde kullanılan sabit ayarlar
MODEL_PATH = os.environ.get("MODEL_PATH", "/app/models/gemma-3-4b-it-Q4_K_M.gguf")
MAX_HISTORY_MESSAGES = 6  # RAM ve CPU süresini korumak için kayan pencere (son 6 mesaj)
MAX_NEW_TOKENS = 256  # Yanıt uzunluğu üst sınırı (CPU'da makul yanıt süresi için)
CONTEXT_SIZE = 1536  # 4 GiB RAM'li c7i-flex.large sunucusunda güvenli KV cache boyutu
SYSTEM_PROMPT = (
    "Sen yalnızca düzgün, doğal ve anlaşılır Türkçe konuşan yardımcı bir yapay zeka asistanısın. "
    "Sorulara kısa, net ve doğru cevaplar ver. Başka dilde kelime kullanma ve emin olmadığın bilgileri uydurma."
)

EXAMPLE_PROMPTS = [
    "Türkiye'nin başkenti ve tarihini özetle",
    "Docker nedir, 3 cümlede açıkla",
    "Yapay zeka hayatımızı nasıl etkiliyor?",
]

TTS_VOICES = {
    "👩 Emel (Kadın)": "tr-TR-EmelNeural",
    "👨 Ahmet (Erkek)": "tr-TR-AhmetNeural",
}

THEMES = ("🎄 Yılbaşı", "🌙 Koyu", "☀️ Açık")

st.set_page_config(
    page_title="Türkçe AI Sohbet",
    page_icon="🎄",
    layout="centered",
    initial_sidebar_state="expanded",
)


def build_new_year_backdrop() -> str:
    """Arka plana yumuşak kar taneleri, üst ışık dizisi ve süslü çam ağacı SVG sahnesi üretir."""
    flakes = [
        (5, 11, 13, 0, 0.42, "16px"),
        (13, 15, 17, -4, 0.30, "-20px"),
        (21, 10, 11, -2, 0.46, "14px"),
        (30, 16, 15, -7, 0.28, "-16px"),
        (39, 12, 12, -1, 0.40, "18px"),
        (48, 14, 16, -9, 0.32, "-15px"),
        (58, 10, 14, -5, 0.44, "14px"),
        (67, 15, 18, -3, 0.28, "-18px"),
        (76, 12, 13, -8, 0.42, "15px"),
        (85, 14, 15, -6, 0.34, "-12px"),
        (93, 11, 12, -2, 0.40, "16px"),
    ]
    flake_spans = "".join(
        f'<span class="snowflake" style="left:{left}%;font-size:{size}px;'
        f'--flake-dur:{dur}s;--flake-delay:{delay}s;'
        f'--flake-opacity:{opacity};--flake-drift:{drift};">❄</span>'
        for left, size, dur, delay, opacity, drift in flakes
    )

    bulb_colors = ["#FBBF24", "#EF4444", "#34D399", "#38BDF8", "#F472B6", "#FDE047"]
    bulbs = "".join(
        f'<span class="fairy-bulb" style="left:{pos}%;background:{bulb_colors[i % len(bulb_colors)]};'
        f'box-shadow:0 0 12px {bulb_colors[i % len(bulb_colors)]};'
        f'animation-delay:{(i % 4) * 0.55:.2f}s;"></span>'
        for i, pos in enumerate(range(4, 98, 6))
    )

    tree_svg = (
        '<svg class="ny-scene-svg" viewBox="0 0 1440 760" preserveAspectRatio="xMidYMax slice" '
        'xmlns="http://www.w3.org/2000/svg">'
        '<defs>'
        '<radialGradient id="starGlow" cx="50%" cy="50%" r="50%">'
        '<stop offset="0%" stop-color="#FDE047" stop-opacity="0.95"/>'
        '<stop offset="45%" stop-color="#F59E0B" stop-opacity="0.35"/>'
        '<stop offset="100%" stop-color="#F59E0B" stop-opacity="0"/>'
        '</radialGradient>'
        '<radialGradient id="treeAura" cx="50%" cy="55%" r="50%">'
        '<stop offset="0%" stop-color="#10B981" stop-opacity="0.22"/>'
        '<stop offset="55%" stop-color="#B91C1C" stop-opacity="0.08"/>'
        '<stop offset="100%" stop-color="#091124" stop-opacity="0"/>'
        '</radialGradient>'
        '<linearGradient id="pineDark" x1="0%" y1="0%" x2="100%" y2="100%">'
        '<stop offset="0%" stop-color="#155E4B"/>'
        '<stop offset="100%" stop-color="#082A21"/>'
        '</linearGradient>'
        '<linearGradient id="pineMid" x1="0%" y1="0%" x2="100%" y2="100%">'
        '<stop offset="0%" stop-color="#1E7A5F"/>'
        '<stop offset="100%" stop-color="#0B3B2D"/>'
        '</linearGradient>'
        '<linearGradient id="snowHill" x1="0%" y1="0%" x2="0%" y2="100%">'
        '<stop offset="0%" stop-color="#CBD5E1" stop-opacity="0.18"/>'
        '<stop offset="100%" stop-color="#0F172A" stop-opacity="0.05"/>'
        '</linearGradient>'
        '</defs>'
        # Yumuşak kar tepeleri (alt ufuk)
        '<path d="M0,695 Q280,635 560,685 T1120,665 T1440,685 L1440,760 L0,760 Z" fill="url(#snowHill)"/>'
        '<path d="M0,725 Q380,680 760,715 T1440,700 L1440,760 L0,760 Z" fill="#E2E8F0" fill-opacity="0.08"/>'
        # Sol arka planda yumuşak çam siluetleri
        '<g opacity="0.34">'
        '<polygon points="110,480 42,630 178,630" fill="#0F3D31"/>'
        '<polygon points="110,540 28,705 192,705" fill="#0B2E25"/>'
        '<rect x="98" y="700" width="24" height="45" rx="4" fill="#3B2314"/>'
        '<polygon points="205,555 155,665 255,665" fill="#134E3E"/>'
        '<polygon points="205,600 142,718 268,718" fill="#0D382C"/>'
        '<circle cx="110" cy="476" r="5" fill="#FDE047" opacity="0.85"/>'
        '</g>'
        # Sağ tarafta süslü ana yılbaşı çam ağacı
        '<g transform="translate(1070, 95)" opacity="0.84">'
        '<ellipse cx="170" cy="370" rx="220" ry="260" fill="url(#treeAura)"/>'
        # Gövde ve hediye kutuları
        '<rect x="148" y="535" width="44" height="82" rx="6" fill="#4A2511"/>'
        '<rect x="82" y="572" width="54" height="44" rx="6" fill="#B91C1C"/>'
        '<rect x="105" y="572" width="8" height="44" fill="#FBBF24"/>'
        '<rect x="82" y="590" width="54" height="8" fill="#FBBF24"/>'
        '<rect x="206" y="582" width="48" height="34" rx="6" fill="#1D4ED8"/>'
        '<rect x="226" y="582" width="8" height="34" fill="#FDE047"/>'
        # Katmanlı çam dalları + uçlarda hafif kar ışıltısı
        '<polygon points="170,295 22,545 318,545" fill="url(#pineDark)"/>'
        '<polygon points="170,210 46,435 294,435" fill="url(#pineMid)"/>'
        '<polygon points="170,135 72,330 268,330" fill="url(#pineDark)"/>'
        '<polygon points="170,72 102,225 238,225" fill="url(#pineMid)"/>'
        # Altın sim şeritleri (garland)
        '<path d="M114,205 Q170,235 226,202" stroke="#FBBF24" stroke-width="3.2" fill="none" stroke-opacity="0.72"/>'
        '<path d="M84,306 Q170,350 256,300" stroke="#FDE047" stroke-width="3.5" fill="none" stroke-opacity="0.68"/>'
        '<path d="M56,412 Q170,466 284,405" stroke="#FBBF24" stroke-width="3.8" fill="none" stroke-opacity="0.65"/>'
        '<path d="M36,518 Q170,572 304,512" stroke="#FDE047" stroke-width="4" fill="none" stroke-opacity="0.6"/>'
        # Renkli yılbaşı süs topları (yakut kırmızı, altın, buz mavisi)
        '<circle class="ornament" cx="145" cy="185" r="7" fill="#EF4444"/>'
        '<circle class="ornament" cx="198" cy="196" r="6.5" fill="#FDE047"/>'
        '<circle class="ornament" cx="122" cy="285" r="8" fill="#38BDF8"/>'
        '<circle class="ornament" cx="176" cy="272" r="8.5" fill="#EF4444"/>'
        '<circle class="ornament" cx="222" cy="296" r="7.5" fill="#FBBF24"/>'
        '<circle class="ornament" cx="100" cy="390" r="9" fill="#FBBF24"/>'
        '<circle class="ornament" cx="162" cy="378" r="8.5" fill="#38BDF8"/>'
        '<circle class="ornament" cx="238" cy="396" r="9.5" fill="#EF4444"/>'
        '<circle class="ornament" cx="84" cy="495" r="10" fill="#EF4444"/>'
        '<circle class="ornament" cx="148" cy="482" r="9" fill="#FDE047"/>'
        '<circle class="ornament" cx="212" cy="498" r="9.5" fill="#38BDF8"/>'
        '<circle class="ornament" cx="268" cy="488" r="9" fill="#FBBF24"/>'
        # Tepedeki parlayan altın yıldız
        '<circle cx="170" cy="64" r="46" fill="url(#starGlow)"/>'
        '<polygon class="tree-star" points="170,34 178,54 200,56 183,70 188,91 170,79 152,91 157,70 140,56 162,54" fill="#FDE047"/>'
        '</g>'
        '</svg>'
    )

    return (
        f'<div class="ny-backdrop" aria-hidden="true">'
        f'<div class="fairy-wire"></div>'
        f'<div class="fairy-lights">{bulbs}</div>'
        f'{tree_svg}'
        f'<div class="snow-layer">{flake_spans}</div>'
        f'</div>'
    )


def apply_theme_css(theme_name: str):
    """Açık, koyu veya yılbaşı temasına göre arayüz stillerini uygular."""
    is_new_year = theme_name == "🎄 Yılbaşı"

    if is_new_year:
        palette = {
            "app_bg": "transparent",
            "app_bg_grad": (
                "radial-gradient(circle at 86% 18%, rgba(245, 158, 11, 0.14) 0%, transparent 38%), "
                "radial-gradient(circle at 14% 12%, rgba(185, 28, 28, 0.16) 0%, transparent 40%), "
                "linear-gradient(165deg, #091124 0%, #0D202A 40%, #0A2E23 76%, #1B1020 100%)"
            ),
            "sidebar_bg": "linear-gradient(180deg, #1E0F1D 0%, #102420 55%, #091817 100%)",
            "card_bg": "rgba(11, 44, 35, 0.78)",
            "user_card_bg": "rgba(127, 29, 29, 0.36)",
            "user_card_border": "rgba(251, 191, 36, 0.42)",
            "card_border": "rgba(245, 197, 66, 0.30)",
            "text_primary": "#FEF9E7",
            "text_secondary": "#B6D0C7",
            "accent": "#FBBF24",
            "btn_bg": "rgba(15, 42, 37, 0.82)",
            "btn_border": "rgba(245, 197, 66, 0.36)",
            "btn_text": "#FEF3C7",
            "btn_hover_bg": "linear-gradient(135deg, #991B1B 0%, #B45309 100%)",
            "btn_hover_border": "#FDE047",
            "btn_hover_text": "#FFFFFF",
            "sidebar_card_bg": "linear-gradient(135deg, rgba(127, 29, 29, 0.35), rgba(15, 52, 42, 0.75))",
            "sidebar_card_accent": "border-left: 3px solid #F59E0B;",
            "input_bg": "rgba(11, 32, 30, 0.92)",
            "input_btn_bg": "linear-gradient(135deg, #DC2626 0%, #D97706 100%)",
            "input_btn_text": "#FFFFFF",
            "code_bg": "rgba(127, 29, 29, 0.42)",
            "code_text": "#FDE68A",
            "shadow": "0 8px 26px rgba(0, 0, 0, 0.38)",
        }
    elif theme_name == "🌙 Koyu":
        palette = {
            "app_bg": "#0B1120",
            "app_bg_grad": "#0B1120",
            "sidebar_bg": "#0F172A",
            "card_bg": "#1E293B",
            "user_card_bg": "#1E293B",
            "user_card_border": "#334155",
            "card_border": "#334155",
            "text_primary": "#F1F5F9",
            "text_secondary": "#94A3B8",
            "accent": "#6366F1",
            "btn_bg": "#1E293B",
            "btn_border": "#334155",
            "btn_text": "#E2E8F0",
            "btn_hover_bg": "#312E81",
            "btn_hover_border": "#6366F1",
            "btn_hover_text": "#FFFFFF",
            "sidebar_card_bg": "#1E293B",
            "sidebar_card_accent": "",
            "input_bg": "#1E293B",
            "input_btn_bg": "#334155",
            "input_btn_text": "#F1F5F9",
            "code_bg": "#1E293B",
            "code_text": "#A5B4FC",
            "shadow": "0 2px 10px rgba(0, 0, 0, 0.28)",
        }
    else:
        palette = {
            "app_bg": "#F8FAFC",
            "app_bg_grad": "#F8FAFC",
            "sidebar_bg": "#FFFFFF",
            "card_bg": "#FFFFFF",
            "user_card_bg": "#FFFFFF",
            "user_card_border": "#E2E8F0",
            "card_border": "#E2E8F0",
            "text_primary": "#0F172A",
            "text_secondary": "#475569",
            "accent": "#4F46E5",
            "btn_bg": "#FFFFFF",
            "btn_border": "#CBD5E1",
            "btn_text": "#1E293B",
            "btn_hover_bg": "#EEF2FF",
            "btn_hover_border": "#4F46E5",
            "btn_hover_text": "#4F46E5",
            "sidebar_card_bg": "#F1F5F9",
            "sidebar_card_accent": "",
            "input_bg": "#FFFFFF",
            "input_btn_bg": "#EEF2FF",
            "input_btn_text": "#4338CA",
            "code_bg": "#EEF2FF",
            "code_text": "#4338CA",
            "shadow": "0 2px 6px rgba(15, 23, 42, 0.04)",
        }

    festive_css = ""
    festive_html = ""
    if is_new_year:
        festive_css = """
        @keyframes snowfall {
            0% { transform: translate3d(0, -8vh, 0) rotate(0deg); opacity: 0; }
            12% { opacity: var(--flake-opacity); }
            88% { opacity: var(--flake-opacity); }
            100% { transform: translate3d(var(--flake-drift), 105vh, 0) rotate(360deg); opacity: 0; }
        }
        @keyframes twinkle {
            0%, 100% { opacity: 0.95; transform: scale(1); }
            50% { opacity: 0.45; transform: scale(0.82); }
        }
        .ny-backdrop {
            position: fixed;
            inset: 0;
            pointer-events: none;
            overflow: hidden;
            z-index: 0;
        }
        .ny-scene-svg {
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
        }
        .fairy-wire {
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 2px;
            background: linear-gradient(90deg, transparent, rgba(251, 191, 36, 0.45), transparent);
        }
        .fairy-lights {
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 18px;
        }
        .fairy-bulb {
            position: absolute;
            top: 3px;
            width: 7px;
            height: 7px;
            border-radius: 50%;
            animation: twinkle 2.4s ease-in-out infinite;
        }
        .ornament {
            animation: twinkle 3.2s ease-in-out infinite;
            transform-box: fill-box;
            transform-origin: center;
        }
        .tree-star {
            filter: drop-shadow(0 0 10px rgba(253, 224, 71, 0.85));
            animation: twinkle 2.8s ease-in-out infinite;
            transform-box: fill-box;
            transform-origin: center;
        }
        .snow-layer {
            position: absolute;
            inset: 0;
        }
        .snowflake {
            position: absolute;
            top: -5vh;
            color: #FFFBEB;
            user-select: none;
            text-shadow: 0 0 8px rgba(253, 230, 138, 0.45);
            animation: snowfall var(--flake-dur) linear infinite;
            animation-delay: var(--flake-delay);
        }
        .festive-pill {
            display: inline-block;
            background: linear-gradient(90deg, rgba(185, 28, 28, 0.52), rgba(217, 119, 6, 0.42), rgba(16, 185, 129, 0.35));
            border: 1px solid rgba(251, 191, 36, 0.55);
            color: #FEF3C7;
            font-size: 0.82rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            padding: 0.32rem 0.95rem;
            border-radius: 999px;
            margin-bottom: 0.9rem;
            box-shadow: 0 4px 14px rgba(185, 28, 28, 0.28);
        }
        """
        festive_html = build_new_year_backdrop()

    st.markdown(
        f"""<style>
        /* Varsayılan Streamlit üst sağ Deploy/menü butonlarını ve alt bilgiyi gizle */
        #MainMenu,
        footer,
        .stDeployButton,
        .stAppDeployButton,
        [data-testid="stAppDeployButton"],
        [data-testid="stToolbarActions"] {{
            display: none !important;
            visibility: hidden !important;
        }}

        /* Ana uygulama, üst bar ve alt giriş alanı arka planları */
        [data-testid="stAppViewContainer"] {{
            background: {palette["app_bg_grad"]} !important;
            color: {palette["text_primary"]};
        }}
        [data-testid="stHeader"] {{
            background: transparent !important;
            color: {palette["text_primary"]};
        }}
        [data-testid="stBottom"],
        [data-testid="stBottom"] > div {{
            background: {palette["app_bg"]} !important;
            color: {palette["text_primary"]};
            position: relative;
            z-index: 2;
        }}

        /* Kenar çubuğu */
        [data-testid="stSidebar"],
        [data-testid="stSidebar"] > div:first-child {{
            background: {palette["sidebar_bg"]} !important;
            border-right: 1px solid {palette["card_border"]};
            z-index: 3;
        }}
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stMetricValue"],
        [data-testid="stMetricLabel"] {{
            color: {palette["text_primary"]} !important;
        }}

        /* Ana kapsayıcı (arka plan çam ağacı ve kar katmanının üstünde kalır) */
        .block-container {{
            position: relative;
            z-index: 2;
            padding-top: 2rem;
            padding-bottom: 5.5rem;
            max-width: 820px;
        }}

        /* Sohbet mesaj balonları */
        [data-testid="stChatMessage"] {{
            background: {palette["card_bg"]} !important;
            border: 1px solid {palette["card_border"]};
            border-radius: 14px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.75rem;
            box-shadow: {palette["shadow"]};
            backdrop-filter: blur(10px);
        }}
        [data-testid="stChatMessage"]:has(.role-user) {{
            background: {palette["user_card_bg"]} !important;
            border-color: {palette["user_card_border"]};
        }}
        [data-testid="stChatMessage"] p,
        [data-testid="stChatMessage"] li,
        [data-testid="stChatMessage"] strong {{
            color: {palette["text_primary"]};
        }}
        [data-testid="stCaptionContainer"] {{
            color: {palette["text_secondary"]} !important;
        }}

        /* Satır içi kod etiketleri (.wav vb.) */
        code {{
            background-color: {palette["code_bg"]} !important;
            color: {palette["code_text"]} !important;
            border: 1px solid {palette["card_border"]};
            padding: 0.12rem 0.42rem;
            border-radius: 6px;
            font-size: 0.86em;
        }}

        /* Sohbet girdi kutusu (metin + mikrofon + dosya eki) */
        [data-testid="stChatInput"],
        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] [data-baseweb="textarea"],
        [data-testid="stChatInput"] [data-baseweb="base-input"] {{
            background-color: {palette["input_bg"]} !important;
            border-color: {palette["card_border"]} !important;
            color: {palette["text_primary"]} !important;
        }}
        [data-testid="stChatInput"] {{
            border: 1px solid {palette["card_border"]} !important;
            border-radius: 16px;
            box-shadow: {palette["shadow"]};
            backdrop-filter: blur(10px);
        }}
        [data-testid="stChatInput"] textarea {{
            background-color: transparent !important;
            color: {palette["text_primary"]} !important;
            caret-color: {palette["text_primary"]} !important;
        }}
        [data-testid="stChatInput"] textarea::placeholder {{
            color: {palette["text_secondary"]} !important;
        }}
        [data-testid="stChatInput"] button {{
            color: {palette["text_secondary"]} !important;
        }}
        [data-testid="stChatInputSubmitButton"] {{
            background: {palette["input_btn_bg"]} !important;
            color: {palette["input_btn_text"]} !important;
            border-radius: 10px !important;
        }}
        [data-testid="stChatInput"] button:hover {{
            color: {palette["accent"]} !important;
        }}

        /* Örnek soru ve aksiyon butonları */
        div.stButton > button {{
            border-radius: 12px;
            border: 1px solid {palette["btn_border"]};
            background: {palette["btn_bg"]};
            color: {palette["btn_text"]};
            font-weight: 500;
            padding: 0.65rem 0.85rem;
            white-space: normal !important;
            height: auto !important;
            min-height: 3.1rem;
            line-height: 1.35;
            backdrop-filter: blur(8px);
            transition: all 0.15s ease;
        }}
        div.stButton > button p {{
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            line-height: 1.35;
        }}
        div.stButton > button:hover {{
            border-color: {palette["btn_hover_border"]};
            color: {palette["btn_hover_text"]};
            background: {palette["btn_hover_bg"]};
        }}

        /* Kenar çubuğu bilgi kartı */
        .sidebar-card {{
            background: {palette["sidebar_card_bg"]};
            border: 1px solid {palette["card_border"]};
            {palette["sidebar_card_accent"]}
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.9rem;
            font-size: 0.86rem;
            color: {palette["text_secondary"]};
        }}
        .sidebar-card strong {{
            color: {palette["text_primary"]};
        }}

        /* Minimalist karşılama alanı (sadece sohbet boşken görünür) */
        .empty-state {{
            text-align: center;
            padding: 4.2rem 1rem 1.5rem 1rem;
            color: {palette["text_secondary"]};
        }}
        .empty-state h2 {{
            color: {palette["text_primary"]};
            font-size: 1.85rem;
            font-weight: 700;
            margin-bottom: 0.45rem;
            letter-spacing: -0.02em;
        }}
        .empty-state p {{
            font-size: 0.95rem;
            margin: 0;
        }}
        {festive_css}
        </style>{festive_html}""",
        unsafe_allow_html=True,
    )


def get_cpu_threads():
    """Fiziksel çekirdek sayısına yakın, dengeli CPU iş parçacığı sayısı döner."""
    cpu_count = os.cpu_count() or 2
    return cpu_count if cpu_count <= 4 else max(2, cpu_count // 2)


@st.cache_resource(show_spinner="Yapay zeka modeli (Gemma 3 4B) belleğe yükleniyor...")
def load_model():
    """GGUF modelini tek seferde CPU belleğine yükler."""
    return Llama(
        model_path=MODEL_PATH,
        n_ctx=CONTEXT_SIZE,
        n_batch=256,
        n_threads=get_cpu_threads(),
        n_gpu_layers=0,
        use_mmap=False,
        verbose=False,
    )


def sanitize_chat_messages(messages):
    """Gemma 3 şablonu için mesajları kesin user/assistant sırasına (alternating) sokar."""
    window = messages[-MAX_HISTORY_MESSAGES:]
    cleaned = []
    for msg in window:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            continue
        # Geçmiş asla assistant ile başlamamalı
        if not cleaned and role == "assistant":
            continue
        # Üst üste aynı rol gelirse (ör. yanıt yarım kesildiyse) sonuncusuyla güncelle
        if cleaned and cleaned[-1]["role"] == role:
            cleaned[-1] = {"role": role, "content": content}
        else:
            cleaned.append({"role": role, "content": content})
    return cleaned


def stream_reply(llm, messages):
    """Gemma 3 4B modelinden Türkçe yanıtı kelime kelime (stream) üretir."""
    recent_messages = sanitize_chat_messages(messages)
    chat_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + recent_messages

    stream = llm.create_chat_completion(
        messages=chat_messages,
        max_tokens=MAX_NEW_TOKENS,
        temperature=0.4,
        top_p=0.9,
        top_k=64,
        repeat_penalty=1.1,
        stream=True,
    )
    for chunk in stream:
        delta = chunk["choices"][0].get("delta", {})
        token = delta.get("content")
        if token:
            yield token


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


async def _edge_tts_bytes(text: str, voice: str) -> bytes:
    """Microsoft Edge Neural TTS ile bellekte MP3 ses verisi üretir."""
    communicate = edge_tts.Communicate(text=text, voice=voice)
    mp3_buffer = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3_buffer.write(chunk["data"])
    return mp3_buffer.getvalue()


def text_to_speech(text: str, voice: str = "tr-TR-EmelNeural"):
    """Asistanın metin cevabını Markdown'dan arındırıp doğal Türkçe (Emel/Ahmet) MP3'e çevirir."""
    clean_text = re.sub(r"[*`#_~]+", "", text).strip()
    if not clean_text:
        return None
    try:
        loop = asyncio.new_event_loop()
        try:
            audio_bytes = loop.run_until_complete(_edge_tts_bytes(clean_text, voice))
        finally:
            loop.close()
        if audio_bytes:
            return audio_bytes
    except Exception:
        pass

    # Edge TTS erişilemezse yedek olarak gTTS'e düş
    try:
        mp3_buffer = io.BytesIO()
        gTTS(text=clean_text, lang="tr").write_to_fp(mp3_buffer)
        mp3_buffer.seek(0)
        return mp3_buffer.read()
    except Exception:
        st.warning("Sesli yanıt (TTS) oluşturulamadı, sadece metin gösteriliyor.")
        return None


# Oturum durumunu başlat
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sol menü (Sidebar)
with st.sidebar:
    st.markdown("### ⚙️ Kontrol Paneli")
    st.markdown(
        """
        <div class="sidebar-card">
            <strong>Model:</strong> Gemma 3 4B Instruct<br>
            <strong>Format:</strong> GGUF (Q4_K_M · CPU)<br>
            <strong>Dil:</strong> Türkçe (STT & TTS)
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_theme = st.radio("🎨 Tema", options=THEMES, index=0, horizontal=True)
    tts_enabled = st.toggle("🔊 Cevapları Sesli Oku (TTS)", value=True)
    selected_voice_label = st.radio(
        "🎙️ Seslendirmen",
        options=list(TTS_VOICES.keys()),
        horizontal=True,
        disabled=not tts_enabled,
    )
    selected_voice = TTS_VOICES[selected_voice_label]

    turn_metric_placeholder = st.empty()
    user_msg_count = sum(1 for m in st.session_state.messages if m["role"] == "user")
    turn_metric_placeholder.metric("Sohbet Turu", f"{user_msg_count} soru")

    st.divider()
    if st.button("🗑️ Sohbeti Temizle", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption(
        "💡 Sohbet kutusundaki mikrofon simgesiyle sesli sorabilir veya "
        "ataç simgesiyle `.wav` ses dosyası ekleyebilirsin."
    )

# Seçilen temaya göre CSS uygula
apply_theme_css(selected_theme)
is_new_year = selected_theme == "🎄 Yılbaşı"
user_avatar = "🎅" if is_new_year else "🧑"
bot_avatar = "🎄" if is_new_year else "🤖"

# Modeli önbellekten yükle
llm = load_model()

# Bekleyen örnek soru varsa al
user_prompt = st.session_state.pop("pending_prompt", None)

# Yazı + mikrofon + .wav eki tek sohbet kutusunun içinde
submission = st.chat_input(
    "Mesajınızı yazın, mikrofonla konuşun veya .wav ekleyin...",
    accept_audio=True,
    accept_file=True,
    file_type=["wav"],
)

if submission:
    prompt_parts = []
    if submission.text and submission.text.strip():
        prompt_parts.append(submission.text.strip())

    # Mikrofon kaydı veya eklenen .wav dosyası varsa metne çevir
    audio_source = submission.audio or (submission.files[0] if submission.files else None)
    if audio_source is not None:
        with st.spinner("Ses metne dönüştürülüyor..."):
            transcribed = speech_to_text(audio_source.getvalue())
        if transcribed:
            prompt_parts.append(transcribed)

    if prompt_parts:
        user_prompt = " ".join(prompt_parts)

# Sohbet boşsa minimalist karşılama ve örnek soru kartları göster
if not st.session_state.messages and not user_prompt:
    festive_badge = (
        '<div class="festive-pill">✨ Mutlu Yıllar 2027 · Yılbaşı Özel ✨</div>'
        if is_new_year
        else ""
    )
    heading = "🎄 Nasıl yardımcı olabilirim?" if is_new_year else "Nasıl yardımcı olabilirim?"
    st.markdown(
        f'<div class="empty-state">{festive_badge}<h2>{heading}</h2>'
        "<p>Sorunu yazabilir, mikrofonla sorabilir veya sohbet kutusundan "
        "<code>.wav</code> dosyası ekleyebilirsin.</p></div>",
        unsafe_allow_html=True,
    )
    cols = st.columns(len(EXAMPLE_PROMPTS))
    for col, sample in zip(cols, EXAMPLE_PROMPTS):
        with col:
            if st.button(sample, use_container_width=True):
                st.session_state.pending_prompt = sample
                st.rerun()

# Önceki sohbet mesajlarını ekranda göster
for msg in st.session_state.messages:
    avatar = user_avatar if msg["role"] == "user" else bot_avatar
    with st.chat_message(msg["role"], avatar=avatar):
        if msg["role"] == "user":
            st.markdown('<span class="role-user"></span>', unsafe_allow_html=True)
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("elapsed"):
                st.caption(f"⏱️ {msg['elapsed']:.1f} sn · Gemma 3 4B")
            if msg.get("audio"):
                st.audio(msg["audio"], format="audio/mp3")

# Yeni kullanıcı girdisi geldiyse LLM'den canlı akışla cevap al
if user_prompt:
    # Önceki yanıt yarıda kesildiyse (son mesaj user kaldıysa) geçmişi temiz tut
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
        st.session_state.messages.pop()

    st.session_state.messages.append({"role": "user", "content": user_prompt})
    user_msg_count = sum(1 for m in st.session_state.messages if m["role"] == "user")
    turn_metric_placeholder.metric("Sohbet Turu", f"{user_msg_count} soru")
    with st.chat_message("user", avatar=user_avatar):
        st.markdown('<span class="role-user"></span>', unsafe_allow_html=True)
        st.markdown(user_prompt)

    with st.chat_message("assistant", avatar=bot_avatar):
        t_start = time.perf_counter()
        reply_text = st.write_stream(stream_reply(llm, st.session_state.messages))
        elapsed = time.perf_counter() - t_start
        reply_text = (reply_text or "").strip()
        st.caption(f"⏱️ {elapsed:.1f} sn · Gemma 3 4B")

        reply_audio = None
        if tts_enabled and reply_text:
            with st.spinner("Sesli yanıt hazırlanıyor..."):
                reply_audio = text_to_speech(reply_text, voice=selected_voice)
            if reply_audio:
                st.audio(reply_audio, format="audio/mp3")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": reply_text,
            "audio": reply_audio,
            "elapsed": elapsed,
        }
    )
