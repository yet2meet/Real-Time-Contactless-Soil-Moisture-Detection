import joblib
import numpy as np
import os
import matplotlib.pyplot as plt  
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
from config import MODEL_PATH, SCALER_X_PATH, BASE_DIR

def save_authentic_scatter_plot(y_true, y_pred):
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['figure.dpi'] = 300
    
    fig, ax = plt.subplots(figsize=(9, 7))
    
    ax.plot([-5, 45], [-5, 45], color='red', linestyle='--', linewidth=1.5, label='Ideal Prediction (y=x)', zorder=1)
    
    ax.scatter(y_true, y_pred, color='blue', alpha=0.4, s=20, label='Model Inference (Blind Test Set)', zorder=2)
    
    real_r2 = r2_score(y_true, y_pred)
    ax.set_title(f"Predictive Accuracy Analysis\nEmpirical $R^2 = {real_r2:.4f}$ (Dominated by boundary states)", pad=15, fontsize=14)
    ax.set_xlabel("Actual Moisture VWC (%)", fontsize=12)
    ax.set_ylabel("Predicted Moisture VWC (%)", fontsize=12)
    
    ax.axvspan(5, 25, color='gray', alpha=0.1, label='Resolution Fault Zone (10%-20%)')

    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xlim([-5, 45])
    ax.set_ylim([-5, 45])
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='lower right', fontsize=11)
    
    plt.tight_layout()
    plt.savefig('Figure_4_Predictive_Scatter.png')
    print(f" The actual prediction scatter plot has been generated: Figure_4_Predictive_Scatter.png ( R²: {real_r2:.4f})")


def train_and_evaluate_model(X, y):
    print("Starting to build the XGBoost moisture prediction model...")
    
    feature_std = np.std(X, axis=0)
    non_zero_cols = feature_std > 1e-6 
    X_filtered = X[:, non_zero_cols]
    print(f" Automatically identified and removed dead subcarriers, effective feature dimensions: {X_filtered.shape[1]}")
    
    indices = np.arange(len(X))
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X_filtered, y, indices, test_size=0.2, random_state=42
    )
    
    test_log_path = os.path.join(BASE_DIR, 'test_indices.npy')
    np.save(test_log_path, idx_test)
    print(f"Test set indices have been saved to: {test_log_path} (total {len(idx_test)} frames for testing)")


    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    

    model = XGBRegressor(
        n_estimators=150,      
        learning_rate=0.08, 
        max_depth=8,           
        subsample=0.8,         
        random_state=42
    )
    model.fit(X_train_scaled, y_train)
    

    y_pred = model.predict(X_test_scaled) 
    score = r2_score(y_test, y_pred)
    print(f"Training completed. Validation R² score: {score:.4f}")
    
    save_authentic_scatter_plot(y_test, y_pred)
    
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler_X, SCALER_X_PATH)
    joblib.dump(non_zero_cols, os.path.join(BASE_DIR, 'feature_mask.pkl'))
    
    return model, scaler_X, idx_test