import streamlit as st
import pandas as pd
import numpy as np
import io

from src.predict import predict_single
from src.evaluation import evaluate_regression, evaluate_classification
from src.preprocessing import load_data
from src.train import build_pipeline, train_and_save_model

# Must be the first Streamlit command
st.set_page_config(
    page_title="Open Source ML Workbench",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern styling
st.markdown("""
<style>
    .stApp {
        font-family: 'Inter', sans-serif;
    }
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #f8f9fa;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #2b2b36;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
        border: 1px solid #3f3f4e;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #00b4d8;
    }
    .metric-label {
        font-size: 1rem;
        color: #a0a0b0;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    hr {
        border-color: #3f3f4e;
    }
</style>
""", unsafe_allow_html=True)

USE_CASES = {
    "House Price Prediction": "house_prices",
    "Customer Churn Prediction": "customer_churn",
    "Student Exam Score Prediction": "student_scores",
    "Loan Approval Prediction": "loan_approval"
}

def render_metric(label, value, format_str="{:.2f}"):
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{format_str.format(value)}</div>
            <div class="metric-label">{label}</div>
        </div>
    """, unsafe_allow_html=True)

def main():
    st.markdown('<div class="main-header">🤖 Open Source ML Workbench</div>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Configuration")
    st.sidebar.markdown("Select an intelligent use case to explore.")
    
    use_case_name = st.sidebar.selectbox("Use Case", list(USE_CASES.keys()))
    use_case_key = USE_CASES[use_case_name]
    
    st.sidebar.markdown("---")
    st.sidebar.info("This application automatically builds and evaluates Scikit-learn models. Ready for Hugging Face Spaces!")
    
    # Tabs
    tab1, tab2 = st.tabs(["🔮 Prediction Dashboard", "📊 Model Evaluation Dashboard"])
    
    with tab1:
        st.subheader(f"Predict: {use_case_name}")
        st.write("Fill in the features below to get a real-time prediction.")
        
        # Dynamic Forms
        input_data = {}
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            
            if use_case_key == "house_prices":
                with col1:
                    input_data['area'] = st.number_input("Area (sq ft)", 500, 5000, 1500)
                    input_data['bedrooms'] = st.number_input("Bedrooms", 1, 6, 3)
                with col2:
                    input_data['bathrooms'] = st.number_input("Bathrooms", 1, 4, 2)
                    input_data['location_score'] = st.slider("Location Score", 1, 10, 5)
                    
            elif use_case_key == "customer_churn":
                with col1:
                    input_data['tenure'] = st.number_input("Tenure (months)", 1, 72, 12)
                    input_data['monthly_charges'] = st.number_input("Monthly Charges ($)", 20.0, 120.0, 50.0)
                with col2:
                    input_data['contract_type'] = st.selectbox("Contract Type", ['Month-to-month', 'One year', 'Two year'])
                    
            elif use_case_key == "student_scores":
                with col1:
                    input_data['study_hours'] = st.number_input("Study Hours/Week", 0.0, 24.0, 5.0)
                    input_data['attendance'] = st.slider("Attendance (%)", 0.0, 100.0, 80.0)
                with col2:
                    input_data['previous_score'] = st.number_input("Previous Score", 0.0, 100.0, 75.0)
                    
            elif use_case_key == "loan_approval":
                with col1:
                    input_data['income'] = st.number_input("Annual Income ($)", 10000, 500000, 60000)
                    input_data['credit_score'] = st.number_input("Credit Score", 300, 850, 650)
                with col2:
                    input_data['loan_amount'] = st.number_input("Loan Amount ($)", 1000, 1000000, 150000)
            
            submit_button = st.form_submit_button(label="Generate Prediction ✨")
            
        if submit_button:
            with st.spinner('Running inference...'):
                try:
                    pred, prob = predict_single(use_case_key, input_data)
                    st.success("Prediction complete!")
                    
                    st.markdown("### Result")
                    
                    if use_case_key == "house_prices":
                        st.metric("Estimated Price", f"${pred:,.2f}")
                    elif use_case_key == "student_scores":
                        st.metric("Predicted Score", f"{pred:.2f} / 100")
                    elif use_case_key == "customer_churn":
                        label = "Will Churn" if pred == 1 else "Will stay"
                        st.metric("Churn Prediction", label, delta=f"{prob*100:.1f}% risk" if pred==1 else "")
                    elif use_case_key == "loan_approval":
                        label = "Approved" if pred == 1 else "Rejected"
                        st.metric("Decision", label, delta=f"{prob*100:.1f}% approval confidence")
                    
                    # Option to download prediction
                    result_df = pd.DataFrame([input_data])
                    result_df['Prediction'] = pred
                    if prob is not None:
                        result_df['Probability'] = prob
                    
                    csv = result_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Prediction as CSV",
                        data=csv,
                        file_name=f'prediction_{use_case_key}.csv',
                        mime='text/csv',
                    )
                    
                except Exception as e:
                    st.error(f"Error during prediction: {e}")
                    
    with tab2:
        st.subheader("Model Evaluation on Test Set")
        st.write("Automatically loads the dataset, splits into train/test, and visualizes model performance.")
        
        if st.button("Run Evaluation"):
            with st.spinner("Extracting Dataset and Computing Metrics..."):
                try:
                    _, X_test, _, y_test = load_data(use_case_key)
                    # Use existing models, assuming they've been generated prior.
                    from src.predict import load_model
                    model = load_model(use_case_key)
                    
                    y_pred = model.predict(X_test)
                    
                    if use_case_key in ["house_prices", "student_scores"]:
                        metrics, fig = evaluate_regression(y_test, y_pred)
                        
                        m1, m2, m3 = st.columns(3)
                        with m1:
                            render_metric("MAE", metrics['mae'])
                        with m2:
                            render_metric("RMSE", metrics['rmse'])
                        with m3:
                            render_metric("R² Score", metrics['r2'])
                            
                        st.plotly_chart(fig, use_container_width=True)
                        
                    else:
                        y_prob = model.predict_proba(X_test)[:, 1]
                        metrics, fig_cm, fig_roc = evaluate_classification(y_test, y_pred, y_prob)
                        
                        m1, m2, m3, m4 = st.columns(4)
                        with m1:
                            render_metric("Accuracy", metrics['accuracy'])
                        with m2:
                            render_metric("Precision", metrics['precision'])
                        with m3:
                            render_metric("Recall", metrics['recall'])
                        with m4:
                            render_metric("F1 Score", metrics['f1'])
                            
                        col1, col2 = st.columns(2)
                        with col1:
                            st.plotly_chart(fig_cm, use_container_width=True)
                        with col2:
                            if fig_roc:
                                st.plotly_chart(fig_roc, use_container_width=True)
                                
                except Exception as e:
                    st.error(f"Error evaluating model: {e}")

if __name__ == "__main__":
    main()
