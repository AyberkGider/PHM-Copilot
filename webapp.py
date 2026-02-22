import streamlit as st
import requests
import pandas as pd
import plotly.express as px

# Sayfa konfigürasyonu
st.set_page_config(
    page_title="PHM Copilot",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- SENİN CSS TASARIMIN (DOKUNULMADI) ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;900&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
        background: transparent !important;
    }

    /* Animasyonlu arka plan katmanı */
    #animated-bg {
        position: fixed;
        top: 0; left: 0;
        width: 100vw;
        height: 100vh;
        z-index: -1;
        background: linear-gradient(-45deg, #1a1a1a, #f5f0eb, #3a3a3a, #e8ddd0, #ffffff, #2c2c2c, #d4cdc4, #0d0d0d, #f0ebe4);
        background-size: 600% 600%;
        animation: gradientShift 18s ease infinite;
    }

    @keyframes gradientShift {
        0%   { background-position: 0% 50%; }
        25%  { background-position: 50% 100%; }
        50%  { background-position: 100% 50%; }
        75%  { background-position: 50% 0%; }
        100% { background-position: 0% 50%; }
    }

    .block-container {
        padding-top: 0 !important;
        max-width: 100% !important;
    }

    .main-title {
        font-size: 64px !important;
        font-weight: 900 !important;
        color: #ffffff !important;
        text-align: center !important;
        padding-top: 70px !important;
        margin-bottom: 35px !important;
        letter-spacing: -1px !important;
        line-height: 1.1 !important;
        text-shadow: 0 2px 20px rgba(0,0,0,0.4) !important;
    }

    [data-testid="stFileUploader"] {
        background: rgba(255, 255, 255, 0.12) !important;
        backdrop-filter: blur(20px) !important;
        -webkit-backdrop-filter: blur(20px) !important;
        border-radius: 35px !important;
        padding: 50px 40px 45px 40px !important;
        max-width: 720px !important;
        margin: 0 auto !important;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.2), inset 0 1px 0 rgba(255,255,255,0.15) !important;
        border: 1px solid rgba(255,255,255,0.18) !important;
    }

    section[data-testid="stFileUploaderDropzone"] {
        border: 2px dashed rgba(255,255,255,0.35) !important;
        border-radius: 22px !important;
        background: rgba(255,255,255,0.06) !important;
        padding: 45px 30px !important;
    }

    section[data-testid="stFileUploaderDropzone"] span,
    section[data-testid="stFileUploaderDropzone"] small,
    section[data-testid="stFileUploaderDropzone"] div {
        color: rgba(255,255,255,0.8) !important;
    }

    section[data-testid="stFileUploaderDropzone"] button {
        background: rgba(255,255,255,0.15) !important;
        color: white !important;
        border: 1px solid rgba(255,255,255,0.3) !important;
        border-radius: 20px !important;
        padding: 12px 36px !important;
        font-weight: 700 !important;
        font-size: 15px !important;
        backdrop-filter: blur(10px) !important;
        transition: all 0.3s ease !important;
    }
    section[data-testid="stFileUploaderDropzone"] button:hover {
        background: rgba(255,255,255,0.25) !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(0,0,0,0.2) !important;
    }

    [data-testid="stFileUploaderDropzone"] svg {
        fill: rgba(255,255,255,0.6) !important;
        stroke: rgba(255,255,255,0.6) !important;
    }

    .sub-caption-wrapper {
        display: flex;
        justify-content: center;
        margin-top: 28px;
        padding-bottom: 80px;
    }
    .sub-caption {
        text-align: center;
        color: rgba(255,255,255,0.75);
        font-weight: 500;
        font-size: 16px;
        max-width: 720px;
        width: 100%;
        letter-spacing: 0.3px;
    }

    .stButton > button {
        background: rgba(255,255,255,0.12) !important;
        color: white !important;
        border: 1px solid rgba(255,255,255,0.25) !important;
        border-radius: 16px !important;
        padding: 16px 40px !important;
        font-weight: 800 !important;
        font-size: 15px !important;
        letter-spacing: 1px !important;
        backdrop-filter: blur(10px) !important;
        transition: all 0.3s ease !important;
    }
    .stButton > button:hover {
        background: rgba(255,255,255,0.22) !important;
        transform: translateY(-2px) !important;
    }

    [data-testid="stMetricValue"] { color: white !important; }
    [data-testid="stMetricLabel"] { color: rgba(255,255,255,0.7) !important; }
    [data-testid="stMetricDelta"] { color: #ff6b6b !important; }
    .stApp h2, .stApp h3 { color: white !important; }

    /* SONUÇ KUTUSU İÇİN EKLEMELER */
    .results-box {
        background: rgba(0, 0, 0, 0.3); /* Daha koyu ve transparan */
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border-radius: 30px;
        padding: 40px;
        margin-top: 50px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        border: 1px solid rgba(255,255,255,0.1);
    }
    
    /* Dataframe'in kendi arka planını şeffaf yap */
    [data-testid="stDataFrame"] {
        background-color: transparent !important;
    }
    
    #MainMenu, footer, header {visibility: hidden;}
    </style>

    <div id="animated-bg"></div>
    """, unsafe_allow_html=True)

# --- Arayüz ---
st.markdown('<h1 class="main-title">WELCOME TO PHM COPILOT</h1>', unsafe_allow_html=True)

uploaded_file = st.file_uploader("", type=["csv", "txt"], label_visibility="collapsed")

st.markdown(
    '<div class="sub-caption-wrapper">'
    '<p class="sub-caption">Upload telemetry data to detect anomalies, predict failures and optimize maintenance schedules</p>'
    '</div>',
    unsafe_allow_html=True
)

# --- Analiz ve Sonuçların Gösterimi ---
if uploaded_file:
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("🚀 INITIATE ANALYSIS ENGINE", use_container_width=True):
            with st.spinner('Processing...'):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/plain")}
                try:
                    # HTTPS Backend çağrısı
                    response = requests.post("https://127.0.0.1:8001/infer", files=files, verify=False)
                    if response.status_code == 200:
                        df = pd.DataFrame(response.json())

                        st.markdown('<div class="results-box">', unsafe_allow_html=True)
                        st.header("📊 Fleet Diagnostics")

                        # Metrikler
                        m1, m2 = st.columns(2)
                        m1.metric("Engines Analyzed", len(df))
                        crit = len(df[df['risk_level'] == 'CRITICAL'])
                        m2.metric("Critical Alerts", crit, delta=crit, delta_color="inverse")

                        st.write("")
                        
                        # --- TABLO DÜZENLEMESİ (KARANLIK MOD) ---
                        # Dataframe'i karanlık temaya uygun hale getiriyoruz
                        st.dataframe(
                            df.style.set_properties(**{
                                'background-color': 'transparent', # Şeffaf arka plan
                                'color': '#e0e0e0', # Kırık beyaz yazı
                                'border-color': 'rgba(255, 255, 255, 0.1)' # İnce beyaz kenarlık
                            }),
                            use_container_width=True,
                            hide_index=True
                        )

                        # --- GRAFİK DÜZENLEMESİ (KARANLIK MOD) ---
                        df['risk_val'] = df['risk_rate'].str.replace('%','').astype(float)
                        fig = px.bar(df, x='unit_id', y='risk_val', color='risk_val', 
                                     color_continuous_scale='RdYlGn_r', title="Risk Severity Distribution")
                        fig.update_layout(
                            paper_bgcolor='rgba(0,0,0,0)', # Şeffaf kağıt rengi
                            plot_bgcolor='rgba(0,0,0,0)', # Şeffaf çizim alanı
                            font_color='white', # Beyaz yazı tipleri
                            title_font_color='white',
                            legend_font_color='white'
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        st.markdown('</div>', unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Connection Error: {e}")