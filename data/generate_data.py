import pandas as pd
import numpy as np
import os

np.random.seed(42)

def generate_house_prices(n=1000):
    area = np.random.normal(1500, 500, n).clip(500, 5000)
    bedrooms = np.random.randint(1, 6, n)
    bathrooms = np.random.randint(1, 4, n)
    location_score = np.random.randint(1, 10, n)
    
    # Base price + area * 100 + ...
    price = 50000 + (area * 150) + (bedrooms * 20000) + (bathrooms * 15000) + (location_score * 25000)
    price += np.random.normal(0, 20000, n) # noise
    
    df = pd.DataFrame({
        'area': area.astype(int),
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'location_score': location_score,
        'price': price.astype(int)
    })
    df.to_csv('house_prices.csv', index=False)
    print("Generated house_prices.csv")

def generate_customer_churn(n=1000):
    tenure = np.random.randint(1, 72, n)
    monthly_charges = np.random.uniform(20, 120, n)
    contract_type = np.random.choice(['Month-to-month', 'One year', 'Two year'], n)
    
    # Probability of churn
    prob = np.zeros(n)
    prob[contract_type == 'Month-to-month'] += 0.4
    prob[contract_type == 'One year'] += 0.1
    prob[contract_type == 'Two year'] += 0.05
    prob += (1 - tenure / 72) * 0.3 # Higher tenure -> lower churn
    prob += (monthly_charges / 120) * 0.2
    prob = np.clip(prob, 0, 1)
    
    churn = np.random.binomial(1, prob)
    
    df = pd.DataFrame({
        'tenure': tenure,
        'monthly_charges': np.round(monthly_charges, 2),
        'contract_type': contract_type,
        'churn': churn
    })
    df.to_csv('customer_churn.csv', index=False)
    print("Generated customer_churn.csv")

def generate_student_scores(n=1000):
    study_hours = np.random.uniform(1, 10, n)
    attendance = np.random.uniform(50, 100, n)
    previous_score = np.random.uniform(40, 100, n)
    
    score = 10 + (study_hours * 3) + (attendance * 0.3) + (previous_score * 0.4)
    # Add non-linearity and noise
    score += np.random.normal(0, 5, n)
    score = np.clip(score, 0, 100)
    
    df = pd.DataFrame({
        'study_hours': np.round(study_hours, 1),
        'attendance': np.round(attendance, 1),
        'previous_score': np.round(previous_score, 1),
        'current_score': np.round(score, 1)
    })
    df.to_csv('student_scores.csv', index=False)
    print("Generated student_scores.csv")

def generate_loan_approval(n=1000):
    income = np.random.normal(60000, 25000, n).clip(20000, 200000)
    credit_score = np.random.normal(650, 80, n).clip(300, 850)
    loan_amount = np.random.normal(150000, 80000, n).clip(10000, 500000)
    
    # Simple logic
    score = (income / 50000) + (credit_score / 150) - (loan_amount / 100000)
    prob = 1 / (1 + np.exp(-(score - 4))) # sigmoid
    
    approval = np.random.binomial(1, prob)
    
    df = pd.DataFrame({
        'income': np.round(income, 2),
        'credit_score': credit_score.astype(int),
        'loan_amount': np.round(loan_amount, 2),
        'approval': approval
    })
    df.to_csv('loan_approval.csv', index=False)
    print("Generated loan_approval.csv")

if __name__ == "__main__":
    os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)
    generate_house_prices()
    generate_customer_churn()
    generate_student_scores()
    generate_loan_approval()
