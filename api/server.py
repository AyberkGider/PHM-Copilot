import os
import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException
from io import BytesIO
from src.infer_pipeline import infer_from_csv

app = FastAPI(title="PHM-Copilot Secure API")

# Proje ana dizini
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Terminalde gördüğümüz tam dosya isimleri
CERT_PATH = os.path.join(BASE_DIR, "localhost+2.pem")
KEY_PATH = os.path.join(BASE_DIR, "localhost+2-key.pem")

@app.post("/infer")
async def infer(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        buffer = BytesIO(contents)
        # Analiz boru hattını çalıştır
        result = infer_from_csv(buffer, BASE_DIR)
        
        last_rows = result.sort_values(["unit_id", "cycle"]).groupby("unit_id").tail(1)
        
        output = []
        for _, row in last_rows.iterrows():
            output.append({
                "unit_id": int(row["unit_id"]),
                "risk_rate": f"%{row['risk_rate']:.1f}",
                "expected_crash_time": f"{row['pred_rul_mono']:.1f} cycles",
                "crash_reason": row["crash_reason"],
                "risk_level": row["risk_level"],
                "action": row["action"]
            })
        return output
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    # Debug: Dosyaların yerini terminale yazdır ki emin olalım
    print(f"🔍 Sertifika aranıyor: {CERT_PATH}")
    
    if not os.path.exists(CERT_PATH):
        print("❌ HATA: localhost+2.pem bulunamadı!")
    else:
        print("✅ Sertifikalar onaylandı. HTTPS başlatılıyor...")
        uvicorn.run(
            "api.server:app", 
            host="127.0.0.1", 
            port=8001, 
            reload=False, # Hata payını azaltmak için reload'u kapattık
            ssl_keyfile=KEY_PATH,
            ssl_certfile=CERT_PATH
        )