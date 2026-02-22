import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap
from xgboost import XGBRegressor


def generate_html_report(
    project_root: str,
    unit_id: int,
    model_choice: str,
    last_row: pd.Series,
    imp_top: pd.DataFrame,
    local_expl: pd.DataFrame,
    shap_df: pd.DataFrame | None,
    pred_last_mono: float | None,
    risk_level: str
) -> str:
    out_dir = os.path.join(project_root, "reports", "generated")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"unit_{unit_id}_report.html")

    html = []
    html.append("<html><head><meta charset='utf-8'><title>PHM Copilot Report</title></head><body>")
    html.append("<h1>PHM Copilot Report</h1>")
    html.append(f"<h2>Unit {unit_id}</h2>")

    html.append("<h3>Configuration</h3><ul>")
    html.append(f"<li>RUL model: {model_choice}</li>")
    html.append("</ul>")

    html.append("<h3>Summary</h3><ul>")
    if "risk_score_pred" in last_row.index and pd.notna(last_row["risk_score_pred"]):
        html.append(f"<li>Risk score (pred-based): {float(last_row['risk_score_pred']):.1f} / 100</li>")
        html.append(f"<li>Risk level: {risk_level}</li>")
    if "risk_score" in last_row.index and pd.notna(last_row["risk_score"]):
        html.append(f"<li>Risk score (label-based): {float(last_row['risk_score']):.1f} / 100</li>")

    html.append(f"<li>Label RUL (last cycle): {float(last_row['RUL']):.0f} cycles</li>")
    if pred_last_mono is not None:
        html.append(f"<li>Predicted RUL (monotone, clipped) at last cycle: {float(pred_last_mono):.2f} cycles</li>")
    html.append(f"<li>Last cycle: {int(last_row['cycle'])}</li>")
    html.append("</ul>")

    html.append("<h3>Top features affecting RUL (global)</h3>")
    html.append(imp_top.to_html(index=False))

    html.append("<h3>Top features (local trends)</h3>")
    html.append(local_expl.head(10).to_html(index=False))

    if shap_df is not None and len(shap_df) > 0:
        html.append("<h3>SHAP explanation (last cycle, local)</h3>")
        html.append("<h4>Top positive contributions (increase predicted RUL)</h4>")
        html.append(shap_df.sort_values("shap_value", ascending=False).head(10).to_html(index=False))
        html.append("<h4>Top negative contributions (decrease predicted RUL)</h4>")
        html.append(shap_df.sort_values("shap_value", ascending=True).head(10).to_html(index=False))

    html.append("<p><i>Note: Pred-based risk uses anomaly + predicted RUL (monotone).</i></p>")
    html.append("</body></html>")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(html))
    return out_path


def make_monotone_nonincreasing(values: pd.Series) -> pd.Series:
    v = values.astype(float).values
    out = v.copy()
    for i in range(1, len(out)):
        if out[i] > out[i - 1]:
            out[i] = out[i - 1]
    return pd.Series(out, index=values.index)


def normalize_0_1(x: pd.Series) -> pd.Series:
    x = x.astype(float)
    mn = float(x.min())
    mx = float(x.max())
    return (x - mn) / (mx - mn + 1e-9)


@st.cache_data
def load_base_data(project_root: str) -> pd.DataFrame:
    labeled_path = os.path.join(project_root, "data", "processed", "train_FD001_labeled.csv")
    anomaly_path = os.path.join(project_root, "data", "processed", "train_FD001_with_anomaly.csv")
    if not os.path.exists(labeled_path):
        raise FileNotFoundError(f"Missing file: {labeled_path}. Run: python src/make_rul_labels.py")
    if not os.path.exists(anomaly_path):
        raise FileNotFoundError(f"Missing file: {anomaly_path}. Run: python src/train_anomaly_iforest.py")

    labeled_df = pd.read_csv(labeled_path)
    anomaly_df = pd.read_csv(anomaly_path)

    return labeled_df.merge(
        anomaly_df[["unit_id", "cycle", "anomaly_score"]],
        on=["unit_id", "cycle"],
        how="left"
    )


@st.cache_data
def load_fe_data(project_root: str) -> pd.DataFrame:
    path = os.path.join(project_root, "data", "processed", "train_FD001_features.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}. Run: python src/make_features_fd001.py")
    return pd.read_csv(path)


@st.cache_data
def load_importance_file(project_root: str, filename: str, top_k: int = 10) -> pd.DataFrame:
    path = os.path.join(project_root, "reports", filename)
    if not os.path.exists(path):
        return pd.DataFrame(columns=["feature", "importance_gain"])
    return pd.read_csv(path).head(top_k)


def add_risk_score_label(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    an = normalize_0_1(out["anomaly_score"])
    rn = normalize_0_1(out["RUL"])
    out["risk_score"] = (100.0 * (0.6 * an + 0.4 * (1.0 - rn))).clip(0, 100)
    return out


def plot_timelines(unit_df: pd.DataFrame) -> None:
    fig_rul = plt.figure()
    plt.plot(unit_df["cycle"], unit_df["RUL"], label="Label RUL")
    if "pred_rul_mono" in unit_df.columns and unit_df["pred_rul_mono"].notna().any():
        plt.plot(unit_df["cycle"], unit_df["pred_rul_mono"], label="Pred RUL (monotone)")
    plt.xlabel("Cycle")
    plt.ylabel("RUL")
    plt.title("RUL vs Cycle")
    plt.legend()
    st.pyplot(fig_rul)

    fig_anom = plt.figure()
    plt.plot(unit_df["cycle"], unit_df["anomaly_score"])
    plt.xlabel("Cycle")
    plt.ylabel("Anomaly Score")
    plt.title("Anomaly Score vs Cycle")
    st.pyplot(fig_anom)

    fig_risk = plt.figure()
    if "risk_score_pred" in unit_df.columns and unit_df["risk_score_pred"].notna().any():
        plt.plot(unit_df["cycle"], unit_df["risk_score_pred"], label="Risk (pred-based)")
    plt.plot(unit_df["cycle"], unit_df["risk_score"], label="Risk (label-based)")
    plt.xlabel("Cycle")
    plt.ylabel("Risk Score (0-100)")
    plt.title("Risk Score vs Cycle")
    plt.legend()
    st.pyplot(fig_risk)


def plot_top_features(unit_df: pd.DataFrame, features: list[str], last_n: int = 200) -> None:
    dfp = unit_df.tail(last_n).copy()
    for f in features:
        if f not in dfp.columns:
            continue
        fig = plt.figure()
        plt.plot(dfp["cycle"], dfp[f])
        plt.xlabel("Cycle")
        plt.ylabel(f)
        plt.title(f"{f} (last {last_n} cycles)")
        st.pyplot(fig)


@st.cache_resource
def load_rul_model(project_root: str, model_filename: str) -> XGBRegressor:
    model_path = os.path.join(project_root, "models", model_filename)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing model: {model_path}")
    m = XGBRegressor()
    m.load_model(model_path)
    return m


def compute_shap_for_unit(
    model: XGBRegressor,
    df_background: pd.DataFrame,
    feature_cols: list[str],
    unit_df: pd.DataFrame,
    background_n: int = 2000
) -> pd.DataFrame:
    x_row = unit_df[feature_cols].iloc[[-1]]
    n = min(background_n, len(df_background))
    background = df_background[feature_cols].sample(n=n, random_state=42)
    explainer = shap.Explainer(model, background)
    shap_values = explainer(x_row)
    return pd.DataFrame({"feature": feature_cols, "shap_value": shap_values.values[0]}).sort_values("shap_value", ascending=False)


def shap_filename(unit_id: int, model_tag: str) -> str:
    return f"shap_unit_{unit_id}_{model_tag}_lastrow.csv"


def save_shap_table(project_root: str, unit_id: int, model_tag: str, shap_df: pd.DataFrame) -> str:
    out_path = os.path.join(project_root, "reports", shap_filename(unit_id, model_tag))
    shap_df.to_csv(out_path, index=False)
    return out_path


def load_shap_table(project_root: str, unit_id: int, model_tag: str) -> pd.DataFrame:
    path = os.path.join(project_root, "reports", shap_filename(unit_id, model_tag))
    if not os.path.exists(path):
        return pd.DataFrame(columns=["feature", "shap_value"])
    return pd.read_csv(path)


def risk_level_from_score(score: float) -> str:
    if score >= 70:
        return "HIGH"
    if score >= 40:
        return "MEDIUM"
    return "LOW"


def main() -> None:
    st.title("PHM Copilot - FD001 Dashboard")

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    base_df = load_base_data(project_root)
    base_df = add_risk_score_label(base_df)

    model_choice = st.selectbox(
        "Select RUL model",
        ["Baseline (raw features)", "Feature-engineered (rolling/trend)"],
        index=1
    )

    if model_choice == "Baseline (raw features)":
        model_filename = "rul_xgb_fd001.json"
        model_tag = "baseline"
        imp_file = "rul_feature_importance_fd001.csv"
    else:
        model_filename = "rul_xgb_fd001_fe.json"
        model_tag = "fe"
        imp_file = "rul_feature_importance_fd001_fe.csv"

    imp_top = load_importance_file(project_root, imp_file, top_k=10)
    st.subheader("Top features affecting RUL (global)")
    if len(imp_top) == 0:
        st.warning(f"Missing importance file: reports/{imp_file}. Generate it first.")
    else:
        st.dataframe(imp_top, width="stretch")

    unit_ids = sorted(base_df["unit_id"].unique().tolist())
    unit_id = st.selectbox("Select unit_id", unit_ids, index=0)

    if model_tag == "baseline":
        unit_df = base_df[base_df["unit_id"] == unit_id].copy().sort_values("cycle")
        feature_cols = ["setting_1", "setting_2", "setting_3"] + [f"s{i}" for i in range(1, 22)]
        background_df = base_df
    else:
        fe_df = load_fe_data(project_root)
        unit_df_model = fe_df[fe_df["unit_id"] == unit_id].copy().sort_values("cycle")

        # merge only anomaly_score, risk_score (NOT RUL) to avoid RUL_x/RUL_y pollution
        unit_df = unit_df_model.merge(
            base_df[base_df["unit_id"] == unit_id][["unit_id", "cycle", "anomaly_score", "risk_score"]],
            on=["unit_id", "cycle"],
            how="left"
        )

        # ensure label RUL comes from FE file (it already has column RUL)
        # drop any accidental suffix columns if they exist
        if "RUL_x" in unit_df.columns:
            unit_df = unit_df.drop(columns=["RUL_x"])
        if "RUL_y" in unit_df.columns:
            unit_df = unit_df.drop(columns=["RUL_y"])

        drop = {"unit_id", "cycle", "RUL", "anomaly_score", "risk_score"}
        feature_cols = [c for c in unit_df.columns if c not in drop]
        background_df = fe_df

    unit_df = unit_df.copy().sort_values("cycle")

    model = load_rul_model(project_root, model_filename)

    # predict RUL (monotone)
    preds = pd.Series(model.predict(unit_df[feature_cols]).astype(float), index=unit_df.index).clip(lower=0.0)
    unit_df["pred_rul_mono"] = make_monotone_nonincreasing(preds)
    pred_last_mono = float(unit_df["pred_rul_mono"].iloc[-1])

    # pred-based risk
    anom_norm = normalize_0_1(unit_df["anomaly_score"].fillna(method="ffill").fillna(method="bfill"))
    pred_rul_norm = normalize_0_1(unit_df["pred_rul_mono"].fillna(method="ffill").fillna(method="bfill"))
    unit_df["risk_score_pred"] = (100.0 * (0.6 * anom_norm + 0.4 * (1.0 - pred_rul_norm))).clip(0, 100)

    pred_risk_last = float(unit_df["risk_score_pred"].iloc[-1])
    risk_level = risk_level_from_score(pred_risk_last)

    if risk_level == "HIGH":
        st.error(f"ALERT: HIGH RISK ({pred_risk_last:.1f}/100)")
    elif risk_level == "MEDIUM":
        st.warning(f"Warning: MEDIUM RISK ({pred_risk_last:.1f}/100)")
    else:
        st.success(f"Status: LOW RISK ({pred_risk_last:.1f}/100)")

    # local trends using top features from the selected model's importance
    if len(imp_top) > 0:
        local_feature_list = [f for f in imp_top["feature"].tolist() if f in unit_df.columns]
    else:
        local_feature_list = [f for f in ["s11", "s4", "s9"] if f in unit_df.columns]

    window = 20
    recent = unit_df.tail(window)
    rows = []
    for f in local_feature_list:
        x = recent["cycle"].values
        y = recent[f].values
        slope = (y[-1] - y[0]) / max(1, (len(x) - 1))
        rows.append({"feature": f, "last_value": float(unit_df[f].iloc[-1]), "slope_last_window": float(slope)})
    local_expl = pd.DataFrame(rows).sort_values("slope_last_window", ascending=False)

    st.subheader("Assistant Summary")
    st.write(f"RUL model: {model_choice}")
    st.write(f"Risk score (pred-based) at last cycle: {pred_risk_last:.1f} / 100  |  Level: {risk_level}")
    st.write(f"Predicted RUL (monotone, clipped) at last cycle: {pred_last_mono:.2f} cycles")
    st.write(f"Label RUL at last cycle: {float(unit_df['RUL'].iloc[-1]):.0f} cycles")
    st.write(f"Risk score (label-based) at last cycle: {float(unit_df['risk_score'].iloc[-1]):.1f} / 100")

    st.write("Top features (local trends over the last window):")
    st.dataframe(local_expl.head(10), width="stretch")

    top3 = local_expl.head(3)["feature"].tolist()
    st.subheader("Top feature plots")
    plot_top_features(unit_df, top3, last_n=200)

    st.subheader("SHAP explanation (last cycle, local)")
    shap_df_existing = load_shap_table(project_root, unit_id, model_tag)
    if st.button("Compute SHAP for selected unit"):
        shap_df_new = compute_shap_for_unit(model, background_df, feature_cols, unit_df, background_n=2000)
        path = save_shap_table(project_root, unit_id, model_tag, shap_df_new)
        st.success(f"SHAP saved: {path}")
        shap_df_existing = shap_df_new

    if len(shap_df_existing) > 0:
        st.write("Top 10 positive contributions (increase predicted RUL):")
        st.dataframe(shap_df_existing.sort_values("shap_value", ascending=False).head(10), width="stretch")
        st.write("Top 10 negative contributions (decrease predicted RUL):")
        st.dataframe(shap_df_existing.sort_values("shap_value", ascending=True).head(10), width="stretch")
    else:
        st.info("No SHAP table found for this unit/model yet. Click 'Compute SHAP for selected unit'.")

    plot_timelines(unit_df)

    st.subheader("Export report")
    if st.button("Generate HTML report"):
        report_path = generate_html_report(
            project_root=project_root,
            unit_id=unit_id,
            model_choice=model_choice,
            last_row=unit_df.iloc[-1],
            imp_top=imp_top,
            local_expl=local_expl,
            shap_df=(shap_df_existing if len(shap_df_existing) > 0 else None),
            pred_last_mono=pred_last_mono,
            risk_level=risk_level
        )
        st.success(f"Report saved: {report_path}")

    st.subheader("Last 10 rows")
    st.dataframe(unit_df.tail(10), width="stretch")


if __name__ == "__main__":
    main()