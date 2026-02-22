import os
import pandas as pd
import numpy as np
import xgboost as xgb
from typing import Tuple

def load_fe_model(project_root: str):
    """Load the trained XGBoost model from the models directory."""
    model_path = os.path.join(project_root, "models", "rul_xgb_fd001_fe.json")
    model = xgb.XGBRegressor()
    model.load_model(model_path)
    return model

def add_rolling_features(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Calculate rolling features for telemetry analysis."""
    df_out = df.copy()
    sensor_cols = [c for c in df.columns if c.startswith('s') or c.startswith('setting')]
    for col in sensor_cols:
        group = df_out.groupby("unit_id")[col]
        df_out[f"{col}_rm{window}"] = group.transform(lambda x: x.rolling(window, min_periods=1).mean())
        df_out[f"{col}_rs{window}"] = group.transform(lambda x: x.rolling(window, min_periods=1).std().fillna(0))
        df_out[f"{col}_sl{window}"] = group.transform(lambda x: x.diff().rolling(window, min_periods=1).mean().fillna(0))
    return df_out

def analyze_crash_reason(row: pd.Series) -> str:
    """Identify the sensor with the highest deviation from its norm as the crash reason."""
    sensors = [f"s{i}" for i in range(1, 22)]
    deviations = {}
    for s in sensors:
        rm_val = row.get(f"{s}_rm20", 0)
        if rm_val != 0:
            # Calculate % deviation from rolling mean
            deviations[s] = abs(row[s] - rm_val) / rm_val
    
    if not deviations: return "General Mechanical Wear"
    top_sensor = max(deviations, key=deviations.get)
    return f"Abnormal Deviation in {top_sensor}"

def get_risk_status(score: float) -> Tuple[str, str]:
    if score >= 90: return "CRITICAL", "AOG - Emergency Maintenance"
    if score >= 75: return "HIGH", "Schedule Immediate Inspection"
    if score >= 50: return "MEDIUM", "Active Monitoring"
    return "LOW", "Routine Operation"

def infer_from_csv(csv_path_or_buffer, project_root: str, window: int = 20) -> pd.DataFrame:
    """Core inference logic with human-readable diagnostic fields."""
    try:
        df = pd.read_csv(csv_path_or_buffer, sep=r'\s+', header=None)
        if df.shape[1] == 26:
            df.columns = ['unit_id', 'cycle', 'setting_1', 'setting_2', 'setting_3'] + [f's{i}' for i in range(1, 22)]
        else:
            csv_path_or_buffer.seek(0)
            df = pd.read_csv(csv_path_or_buffer)
    except Exception:
        csv_path_or_buffer.seek(0)
        df = pd.read_csv(csv_path_or_buffer)

    df_feat = add_rolling_features(df, window=window)
    drop_cols = ["unit_id", "cycle", "RUL"]
    feature_cols = [c for c in df_feat.columns if c not in drop_cols and "anomaly_score" not in c]
    
    model = load_fe_model(project_root)
    df_feat["pred_rul_mono"] = model.predict(df_feat[feature_cols]).clip(0).astype(float)
    df_feat["pred_rul_mono"] = df_feat.groupby("unit_id")["pred_rul_mono"].transform(lambda x: x.cummin())
    
    # Mathematical normalization for risk rate
    # Risk = 1 - (RUL_predicted / RUL_max)
    df_feat["risk_rate"] = (1.0 - (df_feat["pred_rul_mono"] / 135)).clip(0, 1) * 100
    df_feat["crash_reason"] = df_feat.apply(analyze_crash_reason, axis=1)
    
    res = df_feat["risk_rate"].apply(get_risk_status)
    df_feat["risk_level"], df_feat["action"] = zip(*res)
    
    return df_feat