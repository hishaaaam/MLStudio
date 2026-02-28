import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def load_data(use_case):
    if use_case == 'house_prices':
        df = pd.read_csv('data/house_prices.csv')
        X = df.drop('price', axis=1)
        y = df['price']
    elif use_case == 'customer_churn':
        df = pd.read_csv('data/customer_churn.csv')
        X = df.drop('churn', axis=1)
        y = df['churn']
    elif use_case == 'student_scores':
        df = pd.read_csv('data/student_scores.csv')
        X = df.drop('current_score', axis=1)
        y = df['current_score']
    elif use_case == 'loan_approval':
        df = pd.read_csv('data/loan_approval.csv')
        X = df.drop('approval', axis=1)
        y = df['approval']
    else:
        raise ValueError(f"Unknown use case: {use_case}")
    return train_test_split(X, y, test_size=0.2, random_state=42)

def get_preprocessor(use_case):
    if use_case == 'house_prices':
        numeric_features = ['area', 'bedrooms', 'bathrooms', 'location_score']
        preprocessor = ColumnTransformer([
            ('num', StandardScaler(), numeric_features)
        ])
    elif use_case == 'customer_churn':
        numeric_features = ['tenure', 'monthly_charges']
        categorical_features = ['contract_type']
        preprocessor = ColumnTransformer([
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(drop='first'), categorical_features)
        ])
    elif use_case == 'student_scores':
        numeric_features = ['study_hours', 'attendance', 'previous_score']
        preprocessor = ColumnTransformer([
            ('num', StandardScaler(), numeric_features)
        ])
    elif use_case == 'loan_approval':
        numeric_features = ['income', 'credit_score', 'loan_amount']
        preprocessor = ColumnTransformer([
            ('num', StandardScaler(), numeric_features)
        ])
    else:
        raise ValueError(f"Unknown use case: {use_case}")
    
    return preprocessor
