#!/bin/bash

# Scriptin olduğu klasöre git
cd "$(dirname "$0")"

echo "=========================================="
echo "🛡️  PHM Copilot Automated System Initiated"
echo "=========================================="

# 1. Portları Temizle
echo "🧹 Cleaning previous sessions on ports 8001 & 8501..."
kill -9 $(lsof -t -i:8001,8501) 2>/dev/null

# 2. Sanal Ortamı Aktif Et ve Kütüphaneleri Kontrol Et
echo "🐍 Activating AI Environment..."
source .venv/bin/activate

# Plotly ve diğer kritik kütüphanelerin yüklü olduğundan emin ol
echo "📦 Verifying dependencies (Plotly, etc.)..."
pip install plotly requests streamlit uvicorn fastapi pandas xgboost --quiet

# 3. Backend'i Başlat
echo "📡 Starting Secure AI Backend (API)..."
python -m api.server & 

# Backend'in açılması için kısa bir süre bekle
sleep 4

# 4. Frontend'i Başlat
echo "🎨 Launching Dynamic Web Dashboard..."
echo "👉 Safari automatically opening https://127.0.0.1:8501"

streamlit run webapp.py \
    --server.sslCertFile=./localhost+2.pem \
    --server.sslKeyFile=./localhost+2-key.pem

# --- KRİTİK KISIM: Terminalin kapanmasını önle ---
echo ""
echo "=========================================="
echo "✅ System Running. Press enter to stop..."
read
# Enter'a basılınca her şeyi kapat
kill -9 $(lsof -t -i:8001,8501) 2>/dev/null