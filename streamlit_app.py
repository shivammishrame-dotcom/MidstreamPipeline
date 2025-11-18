# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from scipy.optimize import minimize

st.title("DRA and Pressure Recommender System")

# -----------------------------
# Step 1: Upload CSV
# -----------------------------
uploaded_file = st.file_uploader("dataset", type="csv")
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("Dataset preview:", df.head())

    # Make sure columns exist
    required_cols = ['DRA', 'Flowrate', 'Pressure']
    if not all(col in df.columns for col in required_cols):
        st.error(f"CSV must contain columns: {required_cols}")
    else:
        # -----------------------------
        # Step 2: Train XGBoost model
        # -----------------------------
        features = ['DRA', 'Flowrate']
        target = 'Pressure'
        X = df[features]
        y = df[target]

        xgb_model = XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=4,
            random_state=42
        )
        xgb_model.fit(X, y)
        st.success("Model trained successfully!")

        # -----------------------------
        # Step 3: Define cost function
        # -----------------------------
        def total_cost(dra, flowrate):
            pred_pressure = xgb_model.predict(np.array([[dra, flowrate]]))[0]
            cost = dra * 1.8825 + 0.69 + 4.26e-6 * pred_pressure * flowrate
            return cost

        # -----------------------------
        # Step 4: User input for Flowrate
        # -----------------------------
        flowrate_input = st.number_input("Enter Flowrate", min_value=0.0, value=1000.0)

        # -----------------------------
        # Step 5: Optimize DRA
        # -----------------------------
        res = minimize(lambda dra: total_cost(dra[0], flowrate_input), x0=[df['DRA'].mean()], bounds=[(0,100)])
        optimal_dra = res.x[0]
        optimal_pressure = xgb_model.predict(np.array([[optimal_dra, flowrate_input]]))[0]
        min_cost = total_cost(optimal_dra, flowrate_input)

        st.write(f"Recommended DRA: {optimal_dra:.3f}")
        st.write(f"Recommended Pressure: {optimal_pressure:.3f}")
        st.write(f"Minimum Total Cost: {min_cost:.3f}")

        # -----------------------------
        # Step 6: Show full recommendations for dataset
        # -----------------------------
        if st.checkbox("Optimize DRA for all rows"):
            results = []
            for idx, row in df.iterrows():
                flow = row['Flowrate']
                res = minimize(lambda dra: total_cost(dra[0], flow), x0=[row['DRA']], bounds=[(0,100)])
                optimal_dra = res.x[0]
                optimal_pressure = xgb_model.predict(np.array([[optimal_dra, flow]]))[0]
                min_cost = total_cost(optimal_dra, flow)
                results.append({
                    'Flowrate': flow,
                    'Recommended_DRA': optimal_dra,
                    'Recommended_Pressure': optimal_pressure,
                    'Min_Total_Cost': min_cost
                })

            output_df = pd.DataFrame(results)
            st.dataframe(output_df.head())

            # Download CSV
            csv = output_df.to_csv(index=False).encode()
            st.download_button(
                label="Download Optimized Results",
                data=csv,
                file_name='optimized_dra_pressure.csv',
                mime='text/csv'
            )
