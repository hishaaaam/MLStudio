import joblib
import pandas as pd
import os

def load_model(use_case):
    model_path = f"models/{use_case}_model.pkl"
    if not os.path.exists(model_path):
        from src.train import train_and_save_model
        train_and_save_model(use_case)
    return joblib.load(model_path)

def predict_single(use_case, input_dict):
    """
    input_dict should be a dictionary with feature names as keys.
    """
    model = load_model(use_case)
    df = pd.DataFrame([input_dict])
    prediction = model.predict(df)[0]
    
    # For classification, also get probabilities
    probability = None
    if use_case in ['customer_churn', 'loan_approval']:
        probability = model.predict_proba(df)[0][1] # Probability of positive class
        
    return prediction, probability
