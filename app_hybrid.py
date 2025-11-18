import numpy as np
import pickle
from flask import Flask, request, jsonify, render_template
import os
import shap

# --- TENSORFLOW/KERAS IMPORTS (FIXED) ---
# Import the Keras functional API components correctly
import tensorflow as tf
from tensorflow.keras.models import load_model, Model 
# Note: We REMOVED tf.compat.v1.disable_v2_behavior() to fix the tf.data.Dataset error.
# ----------------------------------------

# --- Configuration ---
MODEL_PATH = 'g_diagnet_hybrid_model.keras'
SCALER_TAB_PATH = 'scaler_tab.pkl'
SCALER_TS_PATH = 'scaler_ts.pkl'

# Must match the features used in train_hybrid_model.py
TABULAR_FEATURES = ['Pregnancies', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
N_TIMESTEPS = 7 
TIME_SERIES_FEATURES = [f'Glucose_Day_{i+1}' for i in range(N_TIMESTEPS)]
ALL_FEATURES = TABULAR_FEATURES + TIME_SERIES_FEATURES

app = Flask(__name__)

# --- Global Artifacts ---
model, scaler_tab, scaler_ts, explainer = None, None, None, None

try:
    model = load_model(MODEL_PATH)
    with open(SCALER_TAB_PATH, 'rb') as f:
        scaler_tab = pickle.load(f)
    with open(SCALER_TS_PATH, 'rb') as f:
        scaler_ts = pickle.load(f)
    
    # --- SHAP GradientExplainer Setup (The stable TF2.x method) ---
    # We'll use a dummy background data (10 samples of scaled zeros)
    dummy_background_tab = np.zeros((10, len(TABULAR_FEATURES)))
    dummy_background_ts = np.zeros((10, N_TIMESTEPS, 1))
    
    # We use GradientExplainer instead of DeepExplainer
    # It requires the model and the background data set.
    explainer = shap.GradientExplainer(model, [dummy_background_tab, dummy_background_ts])

    print("✅ Hybrid Model, Scalers, and GradientExplainer loaded successfully.")

except Exception as e:
    # This catch block executes if the model files or SHAP loading fails at startup.
    print(f"❌ Error loading model/scalers/explainer: {e}")

# --- Recommendation Logic ---

def get_report_details(score, shap_values_tab, shap_values_ts):
    """Generates risk level, recommendations, and the top risk driver based on SHAP."""
    
    # 1. Determine Risk Level
    if score >= 0.80:
        risk_level = "VERY HIGH RISK"
        color = "#ff3333"
    elif score >= 0.50:
        risk_level = "HIGH RISK"
        color = "#ffa500"
    else:
        risk_level = "LOW RISK"
        color = "#33cc33"
        
    # 2. Identify Top Risk Driver (SHAP)
    # GradientExplainer returns a list of arrays for each output. We are using a binary model (one output neuron).
    # shap_values_tab and shap_values_ts are the SHAP values for the first (and only) output layer.
    
    # For GradientExplainer, the SHAP values are often 3D. We take the mean absolute SHAP over the axis=0.
    # Note: GradientExplainer returns a list of SHAP value arrays, one for each input layer.
    
    # We must ensure the SHAP arrays are correctly structured, usually (1, N_features, 1) or (1, N_features).
    
    # Flatten the SHAP contribution to get total magnitude per feature
    # Tabular: (1, N_features) -> (N_features,)
    shap_tab_flat = np.abs(shap_values_tab[0]).sum(axis=0) if len(shap_values_tab[0].shape) == 2 else np.abs(shap_values_tab).flatten()
    
    # Time-Series: (1, N_timesteps, 1) -> (N_timesteps,)
    shap_ts_flat = np.abs(shap_values_ts[0]).sum(axis=(0, 1)) if len(shap_values_ts[0].shape) == 3 else np.abs(shap_values_ts).flatten()

    all_shap_values = np.concatenate([shap_tab_flat, shap_ts_flat])
    all_features = TABULAR_FEATURES + TIME_SERIES_FEATURES
    
    top_feature_index = np.argmax(all_shap_values)
    top_risk_driver = all_features[top_feature_index]
    
    # 3. Personalized Action Plan
    # Use generic glucose if the driver is a specific day, otherwise use the specific feature name
    if 'Glucose_Day' in top_risk_driver:
        action_plan = f"Immediate action required! The primary driver is **Glucose Instability (Time-Series)**. Focus on strict diet and exercise to stabilize glucose and manage weight."
    elif 'BMI' == top_risk_driver:
         action_plan = f"High Risk due to **BMI**. Focus on controlling gestational weight gain through nutrition and moderate exercise."
    else:
        action_plan = f"Risk factor **{top_risk_driver}** detected. Consult your physician regarding your specific clinical history and required interventions."
    
    return risk_level, action_plan, top_risk_driver, color

# --- API Routes (No Change Needed Here) ---

@app.route('/')
def home():
    """Render the main HTML input page."""
    return render_template('index_hybrid.html', features=ALL_FEATURES)

@app.route('/predict', methods=['POST'])
def predict():
    """Handles prediction requests."""
    global explainer # Ensure we use the global explainer initialized at startup
    
    if model is None or scaler_tab is None or explainer is None:
        # Provide a more helpful error message in the console and output
        error_msg = 'Model artifacts not loaded or SHAP explainer failed initialization. Check the console output when starting the server.'
        print(f"Prediction Error: {error_msg}")
        return render_template('index_hybrid.html', error=error_msg, features=ALL_FEATURES)

    try:
        data = request.form.to_dict()
        
        # 1. Separate Tabular and Time-Series Inputs
        tab_input_raw = [float(data[f]) for f in TABULAR_FEATURES]
        ts_input_raw = [float(data[f]) for f in TIME_SERIES_FEATURES]
        
        # 2. Reshape and Scale
        tab_input_scaled = scaler_tab.transform(np.array(tab_input_raw).reshape(1, -1))
        
        ts_input_reshaped_1d = np.array(ts_input_raw).reshape(-1, 1)
        ts_input_scaled_1d = scaler_ts.transform(ts_input_reshaped_1d)
        ts_input_scaled = ts_input_scaled_1d.reshape(1, N_TIMESTEPS, 1)
        
        # 3. Predict Probability
        prediction_proba = model.predict([tab_input_scaled, ts_input_scaled])[0][0]
        
        # 4. SHAP Calculation (GradientExplainer syntax)
        # explainer returns a list of arrays: [shap_values_tab, shap_values_ts]
        shap_values_for_inputs = explainer.shap_values([tab_input_scaled, ts_input_scaled])
        
        # 5. Generate Report Details
        # shap_values_for_inputs[0] is the SHAP values for the tabular input
        # shap_values_for_inputs[1] is the SHAP values for the time-series input
        risk_level, action_plan, top_driver, color = get_report_details(
            prediction_proba, 
            shap_values_for_inputs[0],  # Tabular SHAP
            shap_values_for_inputs[1]   # Time-Series SHAP
        )
        
        report_context = {
            'risk_level': risk_level,
            'risk_score': f"{prediction_proba * 100:.2f}%",
            'action_plan': action_plan,
            'top_driver': top_driver,
            'nutrition_recs': [
                "Strict Diet: Focus on low-GI, complex carbohydrates (35-45% of daily calories).",
                "Meal Pattern: Consume 3 small meals and 2-3 structured snacks to prevent glucose spikes.",
                "Activity: Aim for 10-15 minutes of moderate walking after each main meal."
            ],
            'medication_note': 'Medication (Insulin/Metformin) is considered if glycemic targets are not met after 1-2 weeks of intensive diet/exercise therapy. Consult your doctor.',
            'color': color
        }
        
        return render_template('index_hybrid.html', **report_context, features=ALL_FEATURES)

    except Exception as e:
        # Catch and report any remaining runtime errors
        print(f"Prediction Error: {e}")
        return render_template('index_hybrid.html', error=f'Prediction failed. An internal error occurred: {e}', features=ALL_FEATURES)

if __name__ == "__main__":
    app.run(debug=True)
