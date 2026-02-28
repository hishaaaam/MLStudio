# 🚀 ML Full-Stack AutoML App

**Regression + Classification | Multi-Use Case | Hugging Face Ready**

A production-ready full-stack machine learning web application that supports **multiple predefined ML use cases** with automatic prediction and evaluation dashboards.

This project demonstrates an end-to-end ML system including:

* ✅ Dynamic use-case selection
* ✅ Regression + Classification pipelines
* ✅ Automatic evaluation metrics
* ✅ Clean modular architecture
* ✅ Hugging Face Spaces deployment ready
* ✅ Professional UI

---

## 🌟 Live Use Cases

The app currently supports **4 intelligent ML workflows**:

| Use Case                     | Type           | Output                    |
| ---------------------------- | -------------- | ------------------------- |
| 🏠 House Price Prediction    | Regression     | Predicted house price     |
| 🔄 Customer Churn Prediction | Classification | Churn probability + label |
| 🎓 Student Score Prediction  | Regression     | Predicted exam score      |
| 💳 Loan Approval Prediction  | Classification | Approval decision         |

Each pipeline automatically:

* Loads data
* Preprocesses features
* Runs model inference
* Displays evaluation metrics

---

## 🏗️ Project Structure

```
ml-fullstack-app/
│
├── app.py                  # Streamlit entry (HF Spaces compatible)
├── main.py                 # Backend orchestration
├── requirements.txt
├── Dockerfile
│
├── data/                   # Datasets
├── models/                 # Trained model artifacts
├── src/                    # ML pipeline modules
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   └── evaluation.py
│
└── frontend/               # Static UI assets
```

---

## ⚙️ Tech Stack

**Frontend**

* Streamlit
* HTML/CSS (static assets)

**Backend / ML**

* Python
* Scikit-learn
* Pandas, NumPy
* Matplotlib / Seaborn

**Deployment**

* Hugging Face Spaces
* Docker support

---

# 🧪 Evaluation Metrics

## Regression

* MAE
* RMSE
* R² Score
* Actual vs Predicted plots

## Classification

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix
* ROC Curve

---

# 💻 Run Locally (Step-by-Step)

## 1️⃣ Clone the Repository

```bash
git clone <your-repo-url>
cd ml-fullstack-app
```

---

## 2️⃣ Create Virtual Environment (Recommended)

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Mac/Linux

```bash
python -m venv venv
source venv/bin/activate
```

---

## 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4️⃣ Run the App

### Option A — Streamlit (Recommended)

```bash
streamlit run app.py
```

App will open at:

```
http://localhost:8501
```

---

### Option B — Using main.py (if applicable)

```bash
python main.py
```

---

# 🤗 Deploy to Hugging Face Spaces

This project is **fully HF Spaces compatible**.

## Step 1: Create Space

* Go to Hugging Face → Spaces
* Click **Create new Space**
* Choose:

```
SDK: Streamlit
Hardware: CPU Basic
```

---

## Step 2: Upload Files

Upload the entire project **except**:

* `.git/`
* `__pycache__/`
* large unused files

Required files:

* ✅ app.py
* ✅ requirements.txt
* ✅ models/
* ✅ data/
* ✅ src/

---

## Step 3: Space Settings

Ensure:

```
App file: app.py
Python version: 3.10+
```

Hugging Face will automatically build and run.

---

# 🐳 Docker (Optional)

Build locally:

```bash
docker build -t ml-fullstack-app .
docker run -p 8501:8501 ml-fullstack-app
```

---

# 🔧 Key Features

* 🎯 Multi-use-case ML system
* 🧠 Automatic model inference
* 📊 Rich evaluation dashboard
* ⚡ Fast startup (pretrained models)
* 🧩 Modular ML pipeline
* 🚀 Hugging Face ready
* 🎨 Professional UI layout
* 🔁 Reproducible pipelines

---

# 🛠️ Future Improvements

* Auto model selection
* Hyperparameter tuning
* User dataset upload
* Batch prediction
* Model explainability (SHAP/LIME)
* Authentication layer
* API mode

---

# 👤 Author

**Hisham Hidayathulla**

If this project helped you, consider ⭐ starring the repository.

---

# 📜 License

This project is open-source and available under the MIT License.
