import os
import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from src.preprocessing import load_data, get_preprocessor

def build_pipeline(use_case, model_type='rf'):
    preprocessor = get_preprocessor(use_case)
    
    if use_case in ['house_prices', 'student_scores']:
        if model_type == 'linear':
            model = LinearRegression()
        else:
            model = RandomForestRegressor(random_state=42)
    else:
        if model_type == 'logistic':
            model = LogisticRegression(random_state=42)
        else:
            model = RandomForestClassifier(random_state=42)
            
    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', model)
    ])

def train_and_save_model(use_case, model_type='rf'):
    X_train, X_test, y_train, y_test = load_data(use_case)
    pipeline = build_pipeline(use_case, model_type)
    
    pipeline.fit(X_train, y_train)
    
    # Save the pipeline
    os.makedirs('models', exist_ok=True)
    model_path = f"models/{use_case}_model.pkl"
    joblib.dump(pipeline, model_path)
    
    return pipeline, X_test, y_test

if __name__ == "__main__":
    for uc in ['house_prices', 'student_scores']:
        print(f"Training {uc}...")
        train_and_save_model(uc, model_type='rf')
    for uc in ['customer_churn', 'loan_approval']:
        print(f"Training {uc}...")
        train_and_save_model(uc, model_type='rf')
