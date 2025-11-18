import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Model, save_model
from tensorflow.keras.layers import Input, Dense, LSTM, Concatenate, Dropout, Flatten
import pickle
import os

# --- Configuration ---
DATA_PATH = 'diabetes.csv'
MODEL_PATH = 'g_diagnet_hybrid_model.keras'
SCALER_TAB_PATH = 'scaler_tab.pkl'
SCALER_TS_PATH = 'scaler_ts.pkl'
TRAIN_DATA_PATH = 'X_train_data.pkl' # New: Save a subset of training data for SHAP background
N_TIMESTEPS = 7 

# Features for the Tabular Branch (Clinical Risk Factors)
TABULAR_FEATURES = ['Pregnancies', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
# Target
TARGET_FEATURE = 'Outcome'


def synthesize_time_series(df, n_timesteps):
    """Simulates 7-day average glucose readings."""
    ts_data = []
    base_glucose = df['Glucose'].values
    for base in base_glucose:
        noise_magnitude = base * 0.15
        ts = base + np.random.uniform(-noise_magnitude, noise_magnitude, n_timesteps)
        ts_data.append(ts)
    return np.array(ts_data)


def train_hybrid_g_diagnet():
    """Builds and trains the Hybrid Multi-Modal Model."""
    
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found. Please download the Pima Indians Diabetes Dataset.")
        return

    # 1. Load and Prepare Data
    df = pd.read_csv(DATA_PATH)
    cols_to_replace = ['Glucose', 'BloodPressure', 'BMI', 'SkinThickness', 'Insulin']
    for col in cols_to_replace:
        df[col] = df[col].replace(0, df[col].mean())

    # 2. Synthesize Time-Series Data
    X_ts_raw = synthesize_time_series(df, N_TIMESTEPS)
    X_tab_raw = df[TABULAR_FEATURES]
    y = df[TARGET_FEATURE].values
    
    # 3. Scaling
    scaler_tab = StandardScaler()
    X_tab_scaled = scaler_tab.fit_transform(X_tab_raw)
    
    scaler_ts = MinMaxScaler()
    X_ts_scaled = scaler_ts.fit_transform(X_ts_raw.reshape(-1, 1)).reshape(-1, N_TIMESTEPS, 1)

    # 4. Split Data
    X_tab_train, X_tab_test, X_ts_train, X_ts_test, y_train, y_test = train_test_split(
        X_tab_scaled, X_ts_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # NEW: Combine and save a subset of the scaled training data for SHAP background
    # We flatten the time-series data for KernelExplainer's simple input requirement
    X_train_tab_flat = X_tab_train
    X_train_ts_flat = X_ts_train.reshape(X_ts_train.shape[0], X_ts_train.shape[1])
    X_train_combined = np.hstack([X_train_tab_flat, X_train_ts_flat])
    
    # Save 100 samples of combined training data for the SHAP background set
    with open(TRAIN_DATA_PATH, 'wb') as f:
        pickle.dump(X_train_combined[:100], f)

    # 5. Build Hybrid Model Architecture (DNN + LSTM)
    tabular_input = Input(shape=(len(TABULAR_FEATURES),), name='tabular_input')
    x = Dense(32, activation='relu')(tabular_input)
    x = Dropout(0.2)(x)
    tabular_branch = Dense(16, activation='relu', name='tabular_output')(x)
    
    ts_input = Input(shape=(N_TIMESTEPS, 1), name='time_series_input')
    y = LSTM(16, activation='relu')(ts_input)
    ts_branch = Dropout(0.2)(y)
    
    combined = Concatenate()([tabular_branch, ts_branch])
    z = Dense(8, activation='relu')(combined)
    output = Dense(1, activation='sigmoid')(z)

    model = Model(inputs=[tabular_input, ts_input], outputs=output, name='G_DIAGNET_Hybrid_Model')
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    print("\n--- Starting Hybrid G-DIAGNET Training (50 Epochs) ---")
    model.fit(
        {'tabular_input': X_tab_train, 'time_series_input': X_ts_train}, 
        y_train,
        validation_data=({'tabular_input': X_tab_test, 'time_series_input': X_ts_test}, y_test),
        epochs=50,
        batch_size=16,
        verbose=0
    )

    # 6. Save Artifacts
    save_model(model, MODEL_PATH)
    with open(SCALER_TAB_PATH, 'wb') as f:
        pickle.dump(scaler_tab, f)
    with open(SCALER_TS_PATH, 'wb') as f:
        pickle.dump(scaler_ts, f)
        
    print(f"\n✅ Training complete. Model saved to {MODEL_PATH}")
    print(f"✅ Scalers and SHAP background data saved.")

if __name__ == "__main__":
    train_hybrid_g_diagnet()
