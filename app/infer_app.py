import os
import sys
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.infer_pipeline import infer_from_csv


def main() -> None:
    st.title("PHM Copilot - Upload & Inference")

    st.write(
        "Upload a CSV with required columns: unit_id, cycle, setting_1..3, s1..s21. "
        "Optional column: anomaly_score (if included, risk uses anomaly + predicted RUL)."
    )

    uploaded = st.file_uploader("Upload telemetry CSV", type=["csv"])
    window = st.number_input("Rolling window size", min_value=5, max_value=100, value=20, step=1)

    if uploaded is None:
        st.stop()

    if st.button("Run inference"):
        try:
            result = infer_from_csv(uploaded, project_root=PROJECT_ROOT, window=int(window))
        except Exception as e:
            st.error(str(e))
            st.stop()

        st.success("Inference completed.")

        st.subheader("Per-unit summary (last cycle)")
        summary_cols = ["unit_id", "cycle", "pred_rul_mono", "risk_score_pred"]
        last_rows = (
            result.sort_values(["unit_id", "cycle"])
                  .groupby("unit_id")
                  .tail(1)[summary_cols]
                  .sort_values("risk_score_pred", ascending=False)
        )
        st.dataframe(last_rows, width="stretch")

        unit_ids = sorted(result["unit_id"].unique().tolist())
        unit_id = st.selectbox("Select unit_id to inspect", unit_ids, index=0)

        dfu = result[result["unit_id"] == unit_id].sort_values("cycle")

        st.subheader("Predicted RUL vs Cycle")
        fig1 = plt.figure()
        plt.plot(dfu["cycle"], dfu["pred_rul_mono"])
        plt.xlabel("Cycle")
        plt.ylabel("Predicted RUL (monotone)")
        plt.title(f"Unit {unit_id} - Predicted RUL")
        st.pyplot(fig1)

        st.subheader("Risk score vs Cycle")
        fig2 = plt.figure()
        plt.plot(dfu["cycle"], dfu["risk_score_pred"])
        plt.xlabel("Cycle")
        plt.ylabel("Risk score (0-100)")
        plt.title(f"Unit {unit_id} - Risk score")
        st.pyplot(fig2)

        if "risk_component_anomaly" in dfu.columns:
            st.subheader("Risk components (0-1)")
            fig3 = plt.figure()
            plt.plot(dfu["cycle"], dfu["risk_component_anomaly"], label="anomaly_component")
            plt.plot(dfu["cycle"], dfu["risk_component_rul"], label="rul_component")
            plt.xlabel("Cycle")
            plt.ylabel("Component (0-1)")
            plt.title(f"Unit {unit_id} - Risk components")
            plt.legend()
            st.pyplot(fig3)

        st.subheader("Last 20 rows (selected unit)")
        st.dataframe(dfu.tail(20), width="stretch")

        st.subheader("Download results")
        csv_bytes = result.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download results CSV",
            data=csv_bytes,
            file_name="phm_inference_results.csv",
            mime="text/csv"
        )


if __name__ == "__main__":
    main()