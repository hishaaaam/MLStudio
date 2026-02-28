import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import io
import plotly.express as px
import plotly.graph_objects as go

def evaluate_regression(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    # Plot Actual vs Predicted
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y_true, y=y_pred, mode='markers', name='Predictions', marker=dict(color='#00b4d8', opacity=0.6)))
    # Add perfect prediction line
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    fig.add_trace(go.Scatter(x=[min_val, max_val], y=[min_val, max_val], mode='lines', name='Ideal', line=dict(color='red', dash='dash')))
    
    fig.update_layout(
        title="Actual vs Predicted Values",
        xaxis_title="Actual Values",
        yaxis_title="Predicted Values",
        template="plotly_dark",
        margin=dict(l=20, r=20, t=40, b=20)
    )
    
    return {'mae': mae, 'rmse': rmse, 'r2': r2}, fig

def evaluate_classification(y_true, y_pred, y_prob=None):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Confusion Matrix Plot
    cm = confusion_matrix(y_true, y_pred)
    fig_cm = go.Figure(data=go.Heatmap(
                   z=cm,
                   x=['Predicted Negative', 'Predicted Positive'],
                   y=['Actual Negative', 'Actual Positive'],
                   hoverongaps=False,
                   colorscale='Teal'))
    fig_cm.update_layout(title="Confusion Matrix", template="plotly_dark", margin=dict(l=20, r=20, t=40, b=20))
    
    fig_roc = None
    if y_prob is not None:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, name=f'ROC curve (area = {roc_auc:.2f})', line=dict(color='#ff9f1c', width=2)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color='gray', dash='dash'), showlegend=False))
        fig_roc.update_layout(
            title="Receiver Operating Characteristic (ROC)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            template="plotly_dark",
            margin=dict(l=20, r=20, t=40, b=20)
        )
        
    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1}, fig_cm, fig_roc
