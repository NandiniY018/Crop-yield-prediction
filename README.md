# AgriPredict AI — Advanced Crop Yield Prediction & Decision Support System

**AgriPredict AI** is a production-ready, AI-powered agricultural decision-support platform designed to empower farmers, agronomists, and supply chain analysts. Built using Python, Flask, Scikit-learn, and Plotly, the system delivers explainable crop yield predictions, multi-model machine learning benchmarks, real-time weather risk insights, farm financial forecasting, and batch dataset analytics.

---

## 🌟 Key New Features & System Capabilities

### 1. 🤖 Multi-Model Machine Learning Benchmark Suite
- **Comparative Benchmark Pipeline**: Evaluates candidate regressors using strict `train_test_split` to eliminate data leakage.
- **Production Model Auto-Selection**: Automatically deploys the highest-performing model on startup:
  - **Gradient Boosting Regressor**: **$R^2 = 86.1\%$**, **$MAE = 1,060.3\text{ kg}$**, **$RMSE = 1,285.1\text{ kg}$**, **$MAPE = 7.1\%$** (**Active Production Model**)
  - **Ridge Linear Regression**: $R^2 = 63.5\%$, $MAE = 1,753.1\text{ kg}$, $RMSE = 2,081.1\text{ kg}$
  - **Random Forest Regressor**: $R^2 = 62.8\%$, $MAE = 1,726.6\text{ kg}$, $RMSE = 2,100.9\text{ kg}$
  - **Extra Trees Regressor**: $R^2 = 62.3\%$, $MAE = 1,718.5\text{ kg}$, $RMSE = 2,114.5\text{ kg}$
- **Interactive Evaluation Dashboard** (`/model_performance`): Renders Feature Importance rankings alongside 1:1 Regression Actual vs. Predicted scatter plots.

### 2. 💡 Explainable AI (XAI) & Statistical Confidence Bounds
- **Feature Attribution Delta**: Breaks down individual predictions into quantitative feature-level impacts relative to baseline population averages (e.g. `Fertilizer Dosing: +1,420 kg positive impact`, `Thermal Climate: -310 kg heat stress impact`).
- **95% Confidence Interval**: Provides statistical uncertainty bounds ($\pm \text{std error}$) for every harvest yield prediction.

### 3. 🌤️ Weather Intelligence Service Layer (`weather_service.py`)
- Modular service architecture supporting real-time OpenWeather API integration with graceful fallback to empirical regional climate baselines across 16 states.
- Explicit data source labeling (`Live OpenWeather API`, `Cached Regional Climate Baseline`, `Historical`).

### 4. 📁 CSV Dataset Upload & Batch Inference Portal (`/upload_dataset`)
- User-facing dataset upload portal (`templates/dataset_analysis.html`) enabling custom CSV dataset uploads.
- Performs automated data health audits (row counts, missing value inspection, column verification), batch ML yield predictions, and instant CSV result downloads (`/download_batch_predictions`).

### 5. 💰 Mandi Farm Economics & Precision Water Dosing
- **Net Profit Forecaster**: Calculates Net Revenue = Yield $\times$ MSP Rate $-$ Cultivation Costs (Fertilizer, Pesticides, Labor).
- **Precision Water Deficit Engine**: Calculates exact crop irrigation requirements in mm and liters/acre based on crop type and local rainfall.

### 6. 📄 Downloadable PDF & CSV Multi-Format Export
- Client-side PDF export (`html2pdf.js` / `window.print()`) and CSV data export for yield reports, what-if simulations, and analytics dashboards.

---

## 🛠️ Technology Stack

- **Backend Web Server:** Python 3.13, Flask, Flask-SQLAlchemy, Flask-Login
- **Machine Learning & Analytics:** Scikit-learn, Pandas, NumPy, Joblib
- **Data Visualization:** Plotly.js, Plotly Express, Plotly Graph Objects
- **Styling & UI:** TailwindCSS, FontAwesome 6, Plus Jakarta Sans Typography
- **Database:** SQLite ORM (`instance/database.db`)

---

## 📁 Repository Structure Map

```
Crop-Yield-Prediction/
├── app.py                      # Core Flask Server, ML Pipelines & Route Controllers
├── weather_service.py          # Modular Weather Service Layer & Regional Climate Baselines
├── a.csv                       # Empirical Master Agricultural Dataset (496 Records)
├── sample_test_dataset.csv     # Sample CSV File for Testing Batch Upload Portal
├── inventory_prediction_model.pkl # Saved ML Production Regressor Pipeline
├── requirements.txt            # Python Dependencies Specification
├── templates/                  # HTML5 Jinja Templates
│   ├── main_page.html          # Executive Landing Page & Main Overview
│   ├── index.html              # Visual Analytics & 6 Plotly Distribution Charts
│   ├── custom_prediction.html  # Custom Yield Prediction & XAI Attribution Report
│   ├── dataset_analysis.html   # CSV Dataset Upload & Batch Inference Portal
│   ├── model_performance.html  # Multi-Model Benchmark Grid & Feature Importance
│   ├── farmer_advisory.html    # Farmer Hub (Pest Radar & Irrigation Calculator)
│   ├── crop_recommendation.html# AI Optimal Crop Advisor
│   ├── government_schemes.html # Govt Schemes & Subsidy Finder
│   ├── agronomy_calendar.html  # Growth Stage Task Schedule
│   ├── fertilizer_calculator.html # NPK 50kg Bag Converter
│   ├── what_if.html            # Climate & Input Scenario Simulator
│   ├── resource_allocation.html# Regional Water Efficiency Priority Queue
│   ├── compare.html            # State Side-by-Side Comparison
│   ├── stock_management.html   # Inventory Stock Level Insights
│   ├── login.html              # User Login Portal
│   └── signup.html             # User Registration Portal
└── static/                     # CSS, JavaScript & Static Media Assets
```

---

## 🌐 Application Endpoints Reference Table (All 14 Routes Verified 200 OK)

| Endpoint Path | HTTP Method | Description |
| :--- | :--- | :--- |
| **`/`** | `GET` | Main Landing Page & Executive System Overview |
| **`/predict`** | `GET` | Interactive Visual Analytics (6 Plotly Charts) |
| **`/custom_prediction`** | `POST` | AI Custom Yield Prediction Report & XAI Impact |
| **`/farmer_advisory`** | `GET` | Farmer Advisory Hub (Pest Radar & Water Dosing) |
| **`/government_schemes`** | `GET` | Government Schemes & Subsidy Eligibility Finder |
| **`/crop_recommendation`** | `GET/POST` | AI Optimal Crop Advisor |
| **`/agronomy_calendar`** | `GET/POST` | Growth Stage Task Calendar Schedule |
| **`/fertilizer_calculator`**| `GET/POST` | NPK 50kg Fertilizer Bag Converter |
| **`/what_if`** | `GET/POST` | Climate & Input Scenario Simulator |
| **`/resource_allocation`** | `GET` | Regional Water Efficiency Priority Queue |
| **`/model_performance`** | `GET` | Multi-Model Benchmark Grid & Feature Importance |
| **`/upload_dataset`** | `GET/POST` | CSV Dataset Upload & Batch Inference Portal |
| **`/download_batch_predictions`** | `GET` | Batch Prediction CSV File Download |
| **`/compare`** | `GET/POST` | State-by-State Side-by-Side Comparison |

---

## 🚀 Installation & Running Locally

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/NandiniY018/Crop-Yield-Prediction.git
   cd Crop-Yield-Prediction
   ```

2. **Set Up Python Virtual Environment**:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate  # On Windows
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Flask Application**:
   ```bash
   python app.py
   ```

5. **Access in Browser**:
   Open **`http://127.0.0.1:5000`** in your browser.
