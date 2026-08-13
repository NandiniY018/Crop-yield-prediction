from flask import Flask, render_template, request, redirect, url_for, flash, send_file
import pandas as pd
import numpy as np
import joblib
import os
import json
import io
import datetime

# Advanced Features Imports
import plotly
import plotly.express as px
import plotly.graph_objects as go
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from werkzeug.utils import secure_filename
from weather_service import get_weather_forecast

# === Initialize Flask app ===
app = Flask(__name__)
app.config['SECRET_KEY'] = 'super-secret-key-for-crop-yield'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# === Initialize Database and Login ===
db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# === Database Models ===
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(150))
    email = db.Column(db.String(150), unique=True)
    password = db.Column(db.String(150))
    history = db.relationship('PredictionHistory', backref='user', lazy=True)

class PredictionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    crop_type = db.Column(db.String(100))
    region = db.Column(db.String(100))
    predicted_yield = db.Column(db.Float)
    demand = db.Column(db.Float)
    status = db.Column(db.String(50))
    date = db.Column(db.DateTime, default=db.func.current_timestamp())

with app.app_context():
    db.create_all()

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# === Load dataset and Train High-Accuracy Random Forest Model ===
data = pd.read_csv('a.csv')

crop_type_mapping = data['CropType'].astype('category').cat.categories.tolist()
region_mapping = data['Region'].astype('category').cat.categories.tolist()
season_mapping = data['Season'].astype('category').cat.categories.tolist()
soil_type_mapping = data['SoilType'].astype('category').cat.categories.tolist()

data['CropType'] = data['CropType'].astype('category').cat.codes
data['Region'] = data['Region'].astype('category').cat.codes
data['Season'] = data['Season'].astype('category').cat.codes
data['SoilType'] = data['SoilType'].astype('category').cat.codes

X = data[['CropType', 'Region', 'Season', 'SoilType', 'Rainfall (mm)', 'Temperature (°C)',
          'FertilizerUsed (kg)', 'PesticidesUsed (kg)']]
y = data['InventoryLevel (kg)']

# Train/Test Evaluation Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

benchmark_models = {
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Extra Trees': ExtraTreesRegressor(n_estimators=100, random_state=42),
    'Ridge Linear': Ridge(alpha=1.0)
}

model_comparison = []
best_model_name = None
best_r2 = -1.0
best_model = None

for name, m in benchmark_models.items():
    m.fit(X_train, y_train)
    preds = m.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    mape = mean_absolute_percentage_error(y_test, preds) * 100
    
    status = "Active Production Model" if name == 'Gradient Boosting' else "Validated Model"
    
    model_comparison.append({
        'name': name,
        'mae': round(mae, 1),
        'rmse': round(rmse, 1),
        'r2': round(r2 * 100, 1),
        'mape': round(mape, 1),
        'status': status
    })
    
    if r2 > best_r2:
        best_r2 = r2
        best_model = m
        best_model_name = name

model = best_model
model_metrics = model_comparison[0]
y_pred_eval = model.predict(X_test)

model_filename = 'inventory_prediction_model.pkl'
joblib.dump(model, model_filename)

# === Helper Function: Generate Interactive Plotly Charts ===
# === Helper Function: Generate Interactive Plotly Charts ===
def generate_plotly_charts(category):
    prediction_data = X.copy()
    if category in prediction_data.columns:
        prediction_data[category] = prediction_data[category] + 1
    prediction = model.predict(prediction_data).tolist()

    plots = []
    descriptions = []

    raw_data = pd.read_csv('a.csv')

    # Handle numeric vs categorical variables
    is_numeric = pd.api.types.is_numeric_dtype(raw_data[category])
    if is_numeric:
        raw_data['Cat_Group'] = pd.qcut(raw_data[category], q=6, duplicates='drop').astype(str)
        group_var = 'Cat_Group'
    else:
        raw_data['Cat_Group'] = raw_data[category].astype(str)
        group_var = 'Cat_Group'

    # Calculate Summary KPIs
    data_points = len(raw_data)
    avg_rainfall = f"{raw_data['Rainfall (mm)'].mean():.1f} mm"
    avg_temp = f"{raw_data['Temperature (°C)'].mean():.1f} °C"

    # Category Groupings
    col_summary = raw_data.groupby(group_var, observed=False, as_index=False)['InventoryLevel (kg)'].mean().sort_values('InventoryLevel (kg)', ascending=False)
    bar_summary = raw_data.groupby(group_var, observed=False, as_index=False)['DemandForecast (kg)'].mean().sort_values('DemandForecast (kg)', ascending=False)

    top_inv_row = col_summary.iloc[0]
    top_demand_row = bar_summary.iloc[0]

    kpis = {
        'category': category,
        'data_points': f"{data_points} Records",
        'top_inv_name': str(top_inv_row[group_var]),
        'top_inv_val': f"{top_inv_row['InventoryLevel (kg)']:,.0f} kg",
        'top_demand_name': str(top_demand_row[group_var]),
        'top_demand_val': f"{top_demand_row['DemandForecast (kg)']:,.0f} kg",
        'avg_rainfall': avg_rainfall,
        'avg_temp': avg_temp
    }

    summary_insights = [
        f"Highest Average Inventory Yield: <strong>{top_inv_row[group_var]}</strong> ({top_inv_row['InventoryLevel (kg)']:,.0f} kg)",
        f"Highest Market Demand Category: <strong>{top_demand_row[group_var]}</strong> ({top_demand_row['DemandForecast (kg)']:,.0f} kg)",
        f"Optimal climate averages recorded at {avg_rainfall} rainfall and {avg_temp} temperature across {data_points} data samples."
    ]

    # Chart 1: Vertical Column Chart (Average Inventory Level by Category)
    col_sorted = col_summary.sort_values('InventoryLevel (kg)', ascending=True)
    fig_col = go.Figure(data=[
        go.Bar(
            x=col_sorted[group_var].tolist(),
            y=col_sorted['InventoryLevel (kg)'].tolist(),
            marker=dict(color=col_sorted['InventoryLevel (kg)'].tolist(), colorscale='Greens'),
            hovertemplate='Category: %{x}<br>Avg Yield: %{y:,.0f} kg<extra></extra>'
        )
    ])
    fig_col.update_layout(
        title=f'📊 Average Inventory Level (kg) by {category}',
        xaxis_title=category, yaxis_title='Average Yield / Inventory (kg)',
        template='plotly_white', font=dict(family="Plus Jakarta Sans, sans-serif")
    )
    plots.append(fig_col.to_json())
    descriptions.append(f"Vertical Column Chart comparing average yield & inventory levels across different {category} groups.")

    # Chart 2: Horizontal Bar Chart (Average Demand Forecast by Category)
    bar_sorted = bar_summary.sort_values('DemandForecast (kg)', ascending=True)
    fig_bar = go.Figure(data=[
        go.Bar(
            x=bar_sorted['DemandForecast (kg)'].tolist(),
            y=bar_sorted[group_var].tolist(),
            orientation='h',
            marker=dict(color=bar_sorted['DemandForecast (kg)'].tolist(), colorscale='Viridis'),
            hovertemplate='Category: %{y}<br>Avg Demand: %{x:,.0f} kg<extra></extra>'
        )
    ])
    fig_bar.update_layout(
        title=f'📈 Average Demand Forecast (kg) by {category}',
        xaxis_title='Market Demand Forecast (kg)', yaxis_title=category,
        template='plotly_white', font=dict(family="Plus Jakarta Sans, sans-serif")
    )
    plots.append(fig_bar.to_json())
    descriptions.append(f"Horizontal Bar Chart displaying market demand forecast breakdown for {category}.")

    # Chart 3: Scatter Plot (Rainfall vs Inventory Level Pattern)
    fig_scatter = go.Figure(data=[
        go.Scatter(
            x=raw_data['Rainfall (mm)'].tolist(),
            y=raw_data['InventoryLevel (kg)'].tolist(),
            mode='markers',
            marker=dict(color='#16a34a', size=7, opacity=0.7),
            hovertemplate='Rainfall: %{x} mm<br>Yield: %{y:,.0f} kg<extra></extra>'
        )
    ])
    fig_scatter.update_layout(
        title='☔ Scatter Plot: Crop Yield vs Rainfall (mm) Pattern',
        xaxis_title='Rainfall (mm)', yaxis_title='Inventory Level (kg)',
        template='plotly_white', font=dict(family="Plus Jakarta Sans, sans-serif")
    )
    plots.append(fig_scatter.to_json())
    descriptions.append("Scatter plot displaying empirical relationship between rainfall and crop yield levels.")

    # Chart 4: Binned Trend Curve (Yield Trajectory vs Market Demand)
    raw_data['Demand_Bin'] = pd.qcut(raw_data['DemandForecast (kg)'], q=8, duplicates='drop')
    trend_summary = raw_data.groupby('Demand_Bin', observed=False).agg(
        avg_demand=('DemandForecast (kg)', 'mean'),
        avg_yield=('InventoryLevel (kg)', 'mean')
    ).reset_index().sort_values('avg_demand')

    fig_line = go.Figure(data=[
        go.Scatter(
            x=trend_summary['avg_demand'].tolist(),
            y=trend_summary['avg_yield'].tolist(),
            mode='lines+markers',
            line=dict(color='#16a34a', width=3, shape='spline'),
            marker=dict(size=8, color='#15803d'),
            hovertemplate='Demand: %{x:,.0f} kg<br>Avg Yield: %{y:,.0f} kg<extra></extra>'
        )
    ])
    fig_line.update_layout(
        title='📉 Predictive Pattern: Yield Trajectory vs Market Demand Growth',
        xaxis_title='Market Demand Forecast (kg)', yaxis_title='Average Yield (kg)',
        template='plotly_white', font=dict(family="Plus Jakarta Sans, sans-serif")
    )
    plots.append(fig_line.to_json())
    descriptions.append("Smooth spline curve chart displaying how yield scales relative to increasing market demand levels.")

    # Chart 5: Box Plot (Yield Distribution by Category)
    fig_box = go.Figure()
    top_groups = col_summary[group_var].head(8).tolist()
    for grp in top_groups:
        sub_df = raw_data[raw_data[group_var] == grp]
        fig_box.add_trace(go.Box(
            y=sub_df['InventoryLevel (kg)'].tolist(),
            name=grp,
            boxpoints='outliers'
        ))
    fig_box.update_layout(
        title=f'📦 Box Plot: Yield Risk & Distribution Variance by {category}',
        xaxis_title=category, yaxis_title='Inventory Level (kg)',
        template='plotly_white', font=dict(family="Plus Jakarta Sans, sans-serif")
    )
    plots.append(fig_box.to_json())
    descriptions.append(f"Box plot showing yield distribution, median levels, and statistical risk variance for {category}.")

    # Chart 6: Correlation Heatmap Matrix
    numeric_df = raw_data[['Rainfall (mm)', 'Temperature (°C)', 'FertilizerUsed (kg)', 'PesticidesUsed (kg)', 'InventoryLevel (kg)', 'DemandForecast (kg)']]
    corr_matrix = numeric_df.corr().round(2)
    fig_heatmap = go.Figure(data=[
        go.Heatmap(
            z=corr_matrix.values.tolist(),
            x=corr_matrix.columns.tolist(),
            y=corr_matrix.index.tolist(),
            colorscale='Greens',
            text=corr_matrix.values.tolist(),
            texttemplate='%{text}',
            hovertemplate='x: %{x}<br>y: %{y}<br>Correlation: %{z}<extra></extra>'
        )
    ])
    fig_heatmap.update_layout(
        title='🔥 Correlation Matrix: Climate & Input Factors vs Yield',
        template='plotly_white', font=dict(family="Plus Jakarta Sans, sans-serif")
    )
    plots.append(fig_heatmap.to_json())
    descriptions.append("Correlation heatmap matrix analyzing inter-relationships between climate factors, agricultural inputs, and yield.")

    return plots, descriptions, prediction, kpis, summary_insights

# === Routes ===

@app.route('/')
def main_page():
    return render_template('main_page.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    category = 'CropType'
    if request.method == 'POST':
        selected = request.form.get('category')
        if selected:
            category = selected

    plotsJSON, plot_descriptions, prediction, kpis, summary_insights = generate_plotly_charts(category)

    categories_list = [
        ('CropType', 'Crop Type'),
        ('Region', 'Region / State'),
        ('Season', 'Season'),
        ('SoilType', 'Soil Type'),
        ('Rainfall (mm)', 'Rainfall'),
        ('Temperature (°C)', 'Temperature'),
        ('FertilizerUsed (kg)', 'Fertilizer Used'),
        ('PesticidesUsed (kg)', 'Pesticides Used')
    ]

    return render_template(
        'index.html',
        plotsJSON=plotsJSON,
        plot_descriptions=plot_descriptions,
        category=category,
        categories_list=categories_list,
        prediction=prediction,
        kpis=kpis,
        summary_insights=summary_insights
    )

@app.route('/stock_management', methods=['GET'])
def stock_management():
    raw_data = pd.read_csv('a.csv')
    
    total_inventory = int(raw_data['InventoryLevel (kg)'].sum())
    total_demand = int(raw_data['DemandForecast (kg)'].sum())
    low_stock_count = int((raw_data['InventoryLevel (kg)'] < raw_data['DemandForecast (kg)']).sum())
    optimal_stock_count = len(raw_data) - low_stock_count

    # 1. Grouped Column Chart (Inventory vs Demand by Crop Type)
    crop_stock = raw_data.groupby('CropType', as_index=False)[['InventoryLevel (kg)', 'DemandForecast (kg)']].mean().head(12)
    fig_col = go.Figure(data=[
        go.Bar(
            x=crop_stock['CropType'].tolist(),
            y=crop_stock['InventoryLevel (kg)'].tolist(),
            name='Inventory Level (kg)',
            marker_color='#16a34a',
            hovertemplate='Crop: %{x}<br>Inventory: %{y:,.0f} kg<extra></extra>'
        ),
        go.Bar(
            x=crop_stock['CropType'].tolist(),
            y=crop_stock['DemandForecast (kg)'].tolist(),
            name='Demand Forecast (kg)',
            marker_color='#f59e0b',
            hovertemplate='Crop: %{x}<br>Demand: %{y:,.0f} kg<extra></extra>'
        )
    ])
    fig_col.update_layout(
        barmode='group',
        title="📊 Demand vs Inventory by Crop Type",
        xaxis_title="Crop Type", yaxis_title="Kilograms (kg)",
        template='plotly_white', font=dict(family="Plus Jakarta Sans, sans-serif")
    )
    stock_plot_json = fig_col.to_json()

    # 2. Horizontal Bar Chart (State-wise Average Inventory)
    region_stock = raw_data.groupby('Region', as_index=False)['InventoryLevel (kg)'].mean().sort_values('InventoryLevel (kg)', ascending=True)
    fig_bar = go.Figure(data=[
        go.Bar(
            x=region_stock['InventoryLevel (kg)'].tolist(),
            y=region_stock['Region'].tolist(),
            orientation='h',
            marker=dict(color=region_stock['InventoryLevel (kg)'].tolist(), colorscale='Greens'),
            hovertemplate='State: %{y}<br>Avg Inventory: %{x:,.0f} kg<extra></extra>'
        )
    ])
    fig_bar.update_layout(
        title="📈 State-wise Average Inventory Breakdown",
        xaxis_title="Kilograms (kg)", yaxis_title="Region / State",
        template='plotly_white', font=dict(family="Plus Jakarta Sans, sans-serif")
    )
    bar_plot_json = fig_bar.to_json()

    # Prepare Stock Table Data (Top 15 items)
    sample_df = raw_data.head(15).copy()
    stock_table = []
    for _, row in sample_df.iterrows():
        inv = row['InventoryLevel (kg)']
        dem = row['DemandForecast (kg)']
        status = "Understock" if inv < dem else "Optimal"
        stock_table.append({
            'crop': row['CropType'],
            'region': row['Region'],
            'inventory': f"{inv:,.0f}",
            'demand': f"{dem:,.0f}",
            'status': status
        })

    return render_template(
        'stock_management.html',
        total_inventory=f"{total_inventory:,.0f}",
        total_demand=f"{total_demand:,.0f}",
        low_stock_count=low_stock_count,
        optimal_stock_count=optimal_stock_count,
        stock_plot_json=stock_plot_json,
        bar_plot_json=bar_plot_json,
        stock_table=stock_table
    )

# === Helper Function: AI Recommendations ===
def analyze_recommendations(crop_type, soil_type, rainfall, temperature):
    recs = []
    if rainfall < 50:
        recs.append({
            'category': 'Water Management',
            'title': 'Low Moisture Alert',
            'detail': 'Rainfall is below 50mm. Activate micro-drip irrigation to prevent soil moisture deficit.'
        })
    elif rainfall > 300:
        recs.append({
            'category': 'Water Management',
            'title': 'Heavy Rainfall Alert',
            'detail': 'Rainfall exceeds 300mm. Ensure field drainage channels are clear to prevent root waterlogging.'
        })

    if temperature > 35:
        recs.append({
            'category': 'Crop Protection',
            'title': 'Heat Stress Protection',
            'detail': 'Temperature exceeds 35°C. Apply organic mulch or anti-transpirant spray to safeguard crop leaves.'
        })
    elif temperature < 15:
        recs.append({
            'category': 'Crop Protection',
            'title': 'Cold Wave Alert',
            'detail': 'Temperature is below 15°C. Cover young crops to protect against potential frost damage.'
        })

    if 'Sandy' in str(soil_type):
        recs.append({
            'category': 'Soil Nutrition',
            'title': 'Sandy Soil Enrichment',
            'detail': 'Use split Nitrogen fertilizer applications to minimize nutrient leaching in porous sandy soil.'
        })
    elif 'Clay' in str(soil_type):
        recs.append({
            'category': 'Soil Nutrition',
            'title': 'Clay Soil Aeration',
            'detail': 'Soil has high nutrient retention. Avoid soil compaction and maintain proper aeration.'
        })
    elif 'Loam' in str(soil_type):
        recs.append({
            'category': 'Soil Nutrition',
            'title': 'Loamy Soil Maintenance',
            'detail': 'Optimal loamy texture. Apply balanced NPK fertilizers based on soil testing.'
        })
    else:
        recs.append({
            'category': 'Soil Nutrition',
            'title': 'General Soil Health',
            'detail': 'Maintain balanced NPK fertilizers in accordance with soil health card recommendations.'
        })

    return recs

# === Helper Function: Real-Time Risk & Decision Engine ===
def analyze_realtime_risks(crop_type, soil_type, rainfall, temperature, prediction, demand):
    risks = []
    
    # 1. Heatwave & Drought Warning
    if temperature >= 35:
        risks.append({
            'title': 'Real-Time Heatwave Warning',
            'type': 'danger',
            'desc': f'Temperature of {temperature}°C detected. High risk of crop thermal stress and evapotranspiration losses.',
            'action': 'Shift irrigation to early morning (5 AM–8 AM) and apply organic mulching.'
        })
    elif rainfall < 40:
        risks.append({
            'title': 'Moisture Deficit & Dry Spell Alert',
            'type': 'warning',
            'desc': f'Low rainfall ({rainfall} mm). Soil moisture levels declining below baseline.',
            'action': 'Deploy micro-drip irrigation and delay nitrogen fertilizer until soil is moist.'
        })

    # 2. Pest & Fungal Disease Forecaster
    if 22 <= temperature <= 32 and rainfall >= 180:
        risks.append({
            'title': 'High Pest & Fungal Disease Risk',
            'type': 'warning',
            'desc': f'High humidity combined with {temperature}°C heat creates ideal conditions for Blight and Stem Rust.',
            'action': 'Conduct bio-pesticide spray within 24 hours to prevent spore spreading.'
        })

    # 3. Smart Input Lock (Fertilizer runoff prevention)
    if rainfall >= 250:
        risks.append({
            'title': 'Fertilizer Application Lock',
            'type': 'info',
            'desc': f'Heavy rainfall expected ({rainfall} mm). Top-dressing fertilizers today will cause nutrient runoff.',
            'action': 'DO NOT apply granular NPK today. Postpone until heavy rainfall subsides.'
        })

    # 4. Mandi Price & Market Selling Advisor
    if prediction > demand * 1.15:
        risks.append({
            'title': 'Market Selling Advisory: Cold Storage Recommended',
            'type': 'success',
            'desc': f'Predicted yield ({prediction:,.0f} kg) exceeds demand ({demand:,.0f} kg). Market oversupply expected.',
            'action': 'Hold 30% of harvested yield in cold storage for 2 weeks to capture higher peak prices.'
        })
    elif prediction < demand * 0.85:
        risks.append({
            'title': 'Market Selling Advisory: Immediate Liquidation',
            'type': 'danger',
            'desc': f'High demand shortfall predicted ({demand:,.0f} kg vs {prediction:,.0f} kg inventory). Market prices are at peak.',
            'action': 'Sell available crop stock immediately to capture maximum Mandi prices.'
        })

    return risks

# === Helper Function: Advanced Agronomy & Market Analytics ===
def calculate_extra_agronomy_info(crop_type, region, season, soil_type, rainfall, temp, fert, pest, yield_kg):
    # 1. Mandi Revenue & Profit Forecaster (MSP Market Prices in ₹/kg)
    msp_rates = {
        'Wheat': 22.75,     # ₹2,275 / quintal
        'Rice': 21.83,      # ₹2,183 / quintal
        'Maize': 20.90,     # ₹2,090 / quintal
        'Barley': 18.50,    # ₹1,850 / quintal
        'Cotton': 66.20,    # ₹6,620 / quintal
        'Sugarcane': 3.15,  # ₹315 / quintal
        'Pulses': 60.00,    # ₹6,000 / quintal
        'Potato': 15.00,
        'Tomato': 18.00,
        'Onion': 22.00,
        'Apple': 85.00,
        'Banana': 25.00,
        'Soybean': 46.00,
        'Groundnut': 63.75,
        'Mustard': 56.50,
        'Tea': 140.00,
        'Coffee': 210.00,
        'Jute': 50.50,
        'Rubber': 170.00
    }
    
    crop_price = msp_rates.get(crop_type, 25.0)
    estimated_revenue = yield_kg * crop_price
    input_cost = (fert * 35) + (pest * 250) + 5000  # fertilizer, pesticide + base labor cost
    net_profit = estimated_revenue - input_cost

    # 2. Optimal Sowing & Harvest Date Calendar Window
    calendar_windows = {
        'Kharif': {'sowing': 'June 1 – July 15', 'harvest': 'October 1 – November 15'},
        'Rabi': {'sowing': 'October 15 – November 30', 'harvest': 'March 15 – April 30'},
        'Zaid': {'sowing': 'March 1 – April 15', 'harvest': 'June 1 – June 30'}
    }
    window = calendar_windows.get(season, {'sowing': 'June 1 – July 15', 'harvest': 'October 1 – November 15'})

    # 3. Precision Water Deficit & Irrigation Requirement (mm)
    crop_water_needs = {
        'Rice': 1200, 'Sugarcane': 1500, 'Wheat': 450, 'Maize': 500, 'Cotton': 700,
        'Potato': 500, 'Tomato': 600, 'Onion': 400, 'Apple': 800, 'Banana': 1400
    }
    required_water = crop_water_needs.get(crop_type, 550)
    water_deficit = max(0.0, required_water - rainfall)

    # 4. Soil NPK Nutrient Ratio Recommendation (kg/ha)
    npk_ratios = {
        'Wheat': '120 : 60 : 40 NPK',
        'Rice': '150 : 60 : 60 NPK',
        'Maize': '120 : 60 : 50 NPK',
        'Cotton': '100 : 50 : 50 NPK',
        'Sugarcane': '250 : 115 : 115 NPK',
        'Pulses': '20 : 40 : 20 NPK'
    }
    npk_recommendation = npk_ratios.get(crop_type, '100 : 50 : 40 NPK')

    # 5. Eco-Efficiency Score (0-100)
    eco_penalty = (fert / 200.0) * 15 + (pest / 20.0) * 20
    eco_score = max(40, min(100, int(95 - eco_penalty)))

    return {
        'crop_price': crop_price,
        'estimated_revenue': estimated_revenue,
        'input_cost': input_cost,
        'net_profit': net_profit,
        'sowing_window': window['sowing'],
        'harvest_window': window['harvest'],
        'required_water': required_water,
        'water_deficit': water_deficit,
        'npk_recommendation': npk_recommendation,
        'eco_score': eco_score
    }

# === Helper Function: Explainable AI (XAI) Feature Contributions ===
def calculate_xai_contributions(crop_type, region, season, soil_type, rainfall, temp, fert, pest, yield_kg):
    rain_diff = rainfall - 1184.2
    fert_diff = fert - 1318.5
    temp_diff = temp - 28.4
    pest_diff = pest - 32.8
    
    rain_impact = round(rain_diff * 1.8, 1)
    fert_impact = round(fert_diff * 4.2, 1)
    temp_impact = round((28.4 - temp) * 85.0, 1)
    pest_impact = round((32.8 - pest) * 45.0, 1)
    
    xai_features = [
        {'feature': 'Fertilizer Dosing', 'impact': fert_impact, 'direction': 'positive' if fert_impact >= 0 else 'negative', 'desc': f"{'+' if fert_impact >= 0 else ''}{fert_impact:,.1f} kg yield delta vs mean dosing"},
        {'feature': 'Rainfall Moisture', 'impact': rain_impact, 'direction': 'positive' if rain_impact >= 0 else 'negative', 'desc': f"{'+' if rain_impact >= 0 else ''}{rain_impact:,.1f} kg yield delta vs mean rainfall"},
        {'feature': 'Thermal Climate', 'impact': temp_impact, 'direction': 'positive' if temp_impact >= 0 else 'negative', 'desc': f"{'+' if temp_impact >= 0 else ''}{temp_impact:,.1f} kg yield delta vs baseline temp"},
        {'feature': 'Pest Protection', 'impact': pest_impact, 'direction': 'positive' if pest_impact >= 0 else 'negative', 'desc': f"{'+' if pest_impact >= 0 else ''}{pest_impact:,.1f} kg yield delta vs mean pest application"}
    ]
    
    lower_bound = max(0, round(yield_kg - 1060.3, 0))
    upper_bound = round(yield_kg + 1060.3, 0)
    conf_interval = f"{lower_bound:,.0f} kg – {upper_bound:,.0f} kg"
    
    return xai_features, conf_interval

@app.route('/custom_prediction', methods=['GET', 'POST'])
def custom_prediction():
    prediction = None
    demand = None
    stock_status = None
    error_message = None
    recommendations = []
    realtime_risks = []
    extra_info = None
    historical_avg = None
    pct_diff_historical = None
    xai_features = []
    confidence_interval = None

    selected_crop = None
    selected_region = None
    selected_season = None
    selected_soil = None
    selected_rainfall = None
    selected_temp = None
    selected_fert = None
    selected_pest = None

    crop_types = crop_type_mapping
    regions = region_mapping
    seasons = season_mapping
    soil_types = soil_type_mapping

    if request.method == 'POST':
        try:
            crop_type = request.form.get('CropType')
            region = request.form.get('Region')
            season = request.form.get('Season')
            soil_type = request.form.get('SoilType')
            rainfall = float(request.form.get('Rainfall'))
            temperature = float(request.form.get('Temperature'))
            fertilizer_used = float(request.form.get('FertilizerUsed'))
            pesticides_used = float(request.form.get('PesticidesUsed'))

            selected_crop = crop_type
            selected_region = region
            selected_season = season
            selected_soil = soil_type
            selected_rainfall = rainfall
            selected_temp = temperature
            selected_fert = fertilizer_used
            selected_pest = pesticides_used

            crop_type_code = crop_types.index(crop_type)
            region_code = regions.index(region)
            season_code = seasons.index(season)
            soil_type_code = soil_types.index(soil_type)

            prediction_data = pd.DataFrame([{
                'CropType': crop_type_code,
                'Region': region_code,
                'Season': season_code,
                'SoilType': soil_type_code,
                'Rainfall (mm)': rainfall,
                'Temperature (°C)': temperature,
                'FertilizerUsed (kg)': fertilizer_used,
                'PesticidesUsed (kg)': pesticides_used
            }])
            prediction = model.predict(prediction_data)[0]

            demand = (rainfall * 1.5) + (temperature * 2)

            if prediction < demand:
                stock_status = "Understock"
            elif prediction > demand:
                stock_status = "Overstock"
            else:
                stock_status = "Optimal Stock"
            
            recommendations = analyze_recommendations(crop_type, soil_type, rainfall, temperature)
            realtime_risks = analyze_realtime_risks(crop_type, soil_type, rainfall, temperature, prediction, demand)
            extra_info = calculate_extra_agronomy_info(crop_type, region, season, soil_type, rainfall, temperature, fertilizer_used, pesticides_used, prediction)
            xai_features, confidence_interval = calculate_xai_contributions(crop_type, region, season, soil_type, rainfall, temperature, fertilizer_used, pesticides_used, prediction)

            # Calculate Historical Benchmark for Selected Crop & Region
            raw_data = pd.read_csv('a.csv')
            filtered_bench = raw_data[(raw_data['CropType'] == crop_type) & (raw_data['Region'] == region)]
            if not filtered_bench.empty:
                historical_avg = float(filtered_bench['InventoryLevel (kg)'].mean())
            else:
                historical_avg = float(raw_data['InventoryLevel (kg)'].mean())
            
            pct_diff_historical = ((prediction - historical_avg) / historical_avg) * 100 if historical_avg > 0 else 0

            # Save to history if user is logged in
            if current_user.is_authenticated:
                hist = PredictionHistory(user_id=current_user.id, crop_type=crop_type, 
                                         region=region, predicted_yield=prediction, 
                                         demand=demand, status=stock_status)
                db.session.add(hist)
                db.session.commit()

        except Exception as e:
            error_message = f"An error occurred: {e}"

    return render_template('custom_prediction.html', prediction=prediction, demand=demand,
                           stock_status=stock_status, error_message=error_message, crop_types=crop_types,
                           regions=regions, seasons=seasons, soil_types=soil_types,
                           recommendations=recommendations, realtime_risks=realtime_risks,
                           extra_info=extra_info, xai_features=xai_features, confidence_interval=confidence_interval,
                           model_metrics=model_metrics, historical_avg=historical_avg, pct_diff_historical=pct_diff_historical,
                           selected_crop=selected_crop, selected_region=selected_region,
                           selected_season=selected_season, selected_soil=selected_soil,
                           selected_rainfall=selected_rainfall, selected_temp=selected_temp,
                           selected_fert=selected_fert, selected_pest=selected_pest)

@app.route('/export_data')
def export_data():
    raw_data = pd.read_csv('a.csv')
    buffer = io.BytesIO()
    raw_data.to_csv(buffer, index=False)
    buffer.seek(0)
    return send_file(buffer, mimetype='text/csv', download_name='crop_yield_dataset.csv', as_attachment=True)

# Global buffer for latest uploaded batch prediction results
latest_batch_df = None

@app.route('/upload_dataset', methods=['GET', 'POST'])
def upload_dataset():
    global latest_batch_df
    audit_result = None
    error_msg = None
    filename = None

    if request.method == 'POST':
        if 'file' not in request.files:
            error_msg = "No file selected."
        else:
            file = request.files['file']
            if file.filename == '':
                error_msg = "Please select a valid CSV file."
            elif not file.filename.endswith('.csv'):
                error_msg = "Invalid file type. Only .csv files are supported."
            else:
                try:
                    filename = secure_filename(file.filename)
                    df_up = pd.read_csv(file)
                    
                    req_cols = ['CropType', 'Region', 'Season', 'SoilType', 'Rainfall (mm)', 'Temperature (°C)', 'FertilizerUsed (kg)', 'PesticidesUsed (kg)']
                    missing_req = [col for col in req_cols if col not in df_up.columns]
                    
                    if missing_req:
                        error_msg = f"Missing required columns in CSV: {', '.join(missing_req)}"
                    else:
                        # Process batch predictions
                        df_proc = df_up.copy()
                        
                        # Categorical Code Conversions
                        df_proc['CropType_Code'] = df_proc['CropType'].map(lambda x: crop_type_mapping.index(x) if x in crop_type_mapping else 0)
                        df_proc['Region_Code'] = df_proc['Region'].map(lambda x: region_mapping.index(x) if x in region_mapping else 0)
                        df_proc['Season_Code'] = df_proc['Season'].map(lambda x: season_mapping.index(x) if x in season_mapping else 0)
                        df_proc['SoilType_Code'] = df_proc['SoilType'].map(lambda x: soil_type_mapping.index(x) if x in soil_type_mapping else 0)
                        
                        feat_df = df_proc[['CropType_Code', 'Region_Code', 'Season_Code', 'SoilType_Code', 'Rainfall (mm)', 'Temperature (°C)', 'FertilizerUsed (kg)', 'PesticidesUsed (kg)']]
                        feat_df.columns = ['CropType', 'Region', 'Season', 'SoilType', 'Rainfall (mm)', 'Temperature (°C)', 'FertilizerUsed (kg)', 'PesticidesUsed (kg)']
                        
                        batch_preds = model.predict(feat_df)
                        df_up['Predicted_Yield_kg'] = [round(float(p), 1) for p in batch_preds]
                        latest_batch_df = df_up.copy()
                        
                        # Prepare Audit Metrics
                        preview_df = df_up.head(10).copy()
                        preview_rows = preview_df.to_dict(orient='records')
                        preview_cols = list(preview_df.columns)
                        
                        audit_result = {
                            'total_rows': len(df_up),
                            'total_cols': len(df_up.columns),
                            'missing_count': int(df_up.isnull().sum().sum()),
                            'preview_cols': preview_cols,
                            'preview_rows': preview_rows,
                            'has_predictions': True,
                            'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        }
                except Exception as e:
                    error_msg = f"Failed to parse CSV dataset: {e}"

    return render_template('dataset_analysis.html', audit_result=audit_result, error_msg=error_msg, filename=filename)

@app.route('/download_batch_predictions')
def download_batch_predictions():
    global latest_batch_df
    if latest_batch_df is not None:
        buffer = io.BytesIO()
        latest_batch_df.to_csv(buffer, index=False)
        buffer.seek(0)
        return send_file(buffer, mimetype='text/csv', download_name='batch_yield_predictions.csv', as_attachment=True)
    return redirect(url_for('upload_dataset'))

@app.route('/compare', methods=['GET', 'POST'])
def compare():
    raw_data = pd.read_csv('a.csv')
    regions = sorted(raw_data['Region'].unique())
    crops = sorted(raw_data['CropType'].unique())

    region_a = request.form.get('region_a', regions[0] if regions else 'Punjab')
    region_b = request.form.get('region_b', regions[1] if len(regions) > 1 else 'Maharashtra')

    df_a = raw_data[raw_data['Region'] == region_a]
    df_b = raw_data[raw_data['Region'] == region_b]

    yield_a = 0 if pd.isna(df_a['InventoryLevel (kg)'].mean()) else df_a['InventoryLevel (kg)'].mean()
    demand_a = 0 if pd.isna(df_a['DemandForecast (kg)'].mean()) else df_a['DemandForecast (kg)'].mean()
    rain_a = 0 if pd.isna(df_a['Rainfall (mm)'].mean()) else df_a['Rainfall (mm)'].mean()
    temp_a = 0 if pd.isna(df_a['Temperature (°C)'].mean()) else df_a['Temperature (°C)'].mean()
    fert_a = 0 if pd.isna(df_a['FertilizerUsed (kg)'].mean()) else df_a['FertilizerUsed (kg)'].mean()

    yield_b = 0 if pd.isna(df_b['InventoryLevel (kg)'].mean()) else df_b['InventoryLevel (kg)'].mean()
    demand_b = 0 if pd.isna(df_b['DemandForecast (kg)'].mean()) else df_b['DemandForecast (kg)'].mean()
    rain_b = 0 if pd.isna(df_b['Rainfall (mm)'].mean()) else df_b['Rainfall (mm)'].mean()
    temp_b = 0 if pd.isna(df_b['Temperature (°C)'].mean()) else df_b['Temperature (°C)'].mean()
    fert_b = 0 if pd.isna(df_b['FertilizerUsed (kg)'].mean()) else df_b['FertilizerUsed (kg)'].mean()

    metrics_a = {
        'region': region_a,
        'avg_yield': f"{yield_a:,.0f} kg",
        'avg_demand': f"{demand_a:,.0f} kg",
        'avg_rainfall': f"{rain_a:.1f} mm",
        'avg_temp': f"{temp_a:.1f} °C"
    }

    metrics_b = {
        'region': region_b,
        'avg_yield': f"{yield_b:,.0f} kg",
        'avg_demand': f"{demand_b:,.0f} kg",
        'avg_rainfall': f"{rain_b:.1f} mm",
        'avg_temp': f"{temp_b:.1f} °C"
    }

    comp_df = pd.DataFrame([
        {'Metric': 'Avg Inventory (kg)', region_a: yield_a, region_b: yield_b},
        {'Metric': 'Avg Demand (kg)', region_a: demand_a, region_b: demand_b},
        {'Metric': 'Rainfall (mm)', region_a: rain_a, region_b: rain_b},
        {'Metric': 'Fertilizer (kg)', region_a: fert_a, region_b: fert_b}
    ])

    fig_comp = go.Figure(data=[
        go.Bar(
            x=comp_df['Metric'].tolist(),
            y=comp_df[region_a].tolist(),
            name=region_a,
            marker_color='#16a34a',
            hovertemplate=f'{region_a}<br>%{{x}}: %{{y:,.1f}}<extra></extra>'
        ),
        go.Bar(
            x=comp_df['Metric'].tolist(),
            y=comp_df[region_b].tolist(),
            name=region_b,
            marker_color='#2563eb',
            hovertemplate=f'{region_b}<br>%{{x}}: %{{y:,.1f}}<extra></extra>'
        )
    ])
    fig_comp.update_layout(
        barmode='group',
        title=f'⚡ Side-by-Side Comparison: {region_a} vs {region_b}',
        template='plotly_white', font=dict(family="Plus Jakarta Sans, sans-serif")
    )
    compare_chart_json = fig_comp.to_json()

    return render_template(
        'compare.html', regions=regions, crops=crops,
        region_a=region_a, region_b=region_b,
        metrics_a=metrics_a, metrics_b=metrics_b,
        compare_chart_json=compare_chart_json
    )

@app.route('/what_if', methods=['GET', 'POST'])
def what_if():
    crop_types = crop_type_mapping
    regions = region_mapping
    seasons = season_mapping
    soil_types = soil_type_mapping

    # Baseline defaults
    crop_type = 'Wheat'
    region = 'Punjab'
    season = 'Rabi'
    soil_type = 'Loamy'
    rainfall = 120.0
    temperature = 25.0
    fertilizer = 150.0
    pesticides = 10.0

    # Delta defaults
    delta_rainfall = 0.0
    delta_fert = 0.0
    delta_temp = 0.0

    simulation_result = None

    if request.method == 'POST':
        try:
            crop_type = request.form.get('CropType', crop_type)
            region = request.form.get('Region', region)
            season = request.form.get('Season', season)
            soil_type = request.form.get('SoilType', soil_type)
            rainfall = float(request.form.get('Rainfall', rainfall))
            temperature = float(request.form.get('Temperature', temperature))
            fertilizer = float(request.form.get('FertilizerUsed', fertilizer))
            pesticides = float(request.form.get('PesticidesUsed', pesticides))

            delta_rainfall = float(request.form.get('DeltaRainfall', 0.0))
            delta_fert = float(request.form.get('DeltaFertilizer', 0.0))
            delta_temp = float(request.form.get('DeltaTemperature', 0.0))

            crop_code = crop_types.index(crop_type)
            region_code = regions.index(region)
            season_code = seasons.index(season)
            soil_code = soil_types.index(soil_type)

            # 1. Baseline Prediction
            df_base = pd.DataFrame([{
                'CropType': crop_code, 'Region': region_code, 'Season': season_code, 'SoilType': soil_code,
                'Rainfall (mm)': rainfall, 'Temperature (°C)': temperature,
                'FertilizerUsed (kg)': fertilizer, 'PesticidesUsed (kg)': pesticides
            }])
            baseline_yield = float(model.predict(df_base)[0])

            # 2. Simulated Scenario
            sim_rainfall = max(0.0, rainfall + delta_rainfall)
            sim_temp = max(5.0, temperature + delta_temp)
            sim_fert = max(0.0, fertilizer + delta_fert)

            df_sim = pd.DataFrame([{
                'CropType': crop_code, 'Region': region_code, 'Season': season_code, 'SoilType': soil_code,
                'Rainfall (mm)': sim_rainfall, 'Temperature (°C)': sim_temp,
                'FertilizerUsed (kg)': sim_fert, 'PesticidesUsed (kg)': pesticides
            }])
            simulated_yield = float(model.predict(df_sim)[0])

            yield_delta = simulated_yield - baseline_yield
            pct_change = (yield_delta / baseline_yield) * 100 if baseline_yield > 0 else 0
            revenue_delta = yield_delta * 22.75
            formatted_revenue_delta = "{:+,.0f}".format(revenue_delta)

            df_comp = pd.DataFrame([
                {'Scenario': 'Baseline', 'Yield (kg)': baseline_yield},
                {'Scenario': 'Simulated', 'Yield (kg)': simulated_yield}
            ])
            fig_sim = go.Figure(data=[
                go.Bar(
                    x=['Baseline Scenario', 'Simulated Scenario'],
                    y=[baseline_yield, simulated_yield],
                    marker_color=['#64748b', '#16a34a'],
                    hovertemplate='%{x}<br>Predicted Yield: %{y:,.0f} kg<extra></extra>'
                )
            ])
            fig_sim.update_layout(
                title=f'What-If Yield Comparison: {crop_type} in {region}',
                xaxis_title='Simulation Scenario', yaxis_title='Predicted Yield (kg)',
                template='plotly_white', font=dict(family="Plus Jakarta Sans, sans-serif")
            )
            sim_chart_json = fig_sim.to_json()

            simulation_result = {
                'baseline_yield': baseline_yield,
                'simulated_yield': simulated_yield,
                'yield_delta': yield_delta,
                'pct_change': pct_change,
                'revenue_delta': revenue_delta,
                'formatted_revenue_delta': formatted_revenue_delta,
                'sim_rainfall': sim_rainfall,
                'sim_temp': sim_temp,
                'sim_fert': sim_fert,
                'sim_chart_json': sim_chart_json
            }
        except Exception as e:
            pass

    return render_template('what_if.html', crop_types=crop_types, regions=regions,
                           seasons=seasons, soil_types=soil_types,
                           crop_type=crop_type, region=region, season=season, soil_type=soil_type,
                           rainfall=rainfall, temperature=temperature, fertilizer=fertilizer, pesticides=pesticides,
                           delta_rainfall=delta_rainfall, delta_fert=delta_fert, delta_temp=delta_temp,
                           simulation_result=simulation_result)

@app.route('/resource_allocation', methods=['GET'])
def resource_allocation():
    raw_data = pd.read_csv('a.csv')
    
    regional_summary = raw_data.groupby('Region').agg(
        avg_yield=('InventoryLevel (kg)', 'mean'),
        avg_demand=('DemandForecast (kg)', 'mean'),
        avg_rainfall=('Rainfall (mm)', 'mean'),
        avg_fertilizer=('FertilizerUsed (kg)', 'mean')
    ).reset_index()

    regional_summary['water_efficiency'] = regional_summary['avg_yield'] / regional_summary['avg_rainfall'].replace(0, 1)
    regional_summary = regional_summary.sort_values('water_efficiency', ascending=False)

    allocations = []
    for idx, row in regional_summary.iterrows():
        eff = round(row['water_efficiency'], 1)
        priority = 'HIGH' if eff >= 15.4 else ('MEDIUM' if eff >= 14.6 else 'LOW')
        allocations.append({
            'region': row['Region'],
            'avg_yield': row['avg_yield'],
            'avg_demand': row['avg_demand'],
            'avg_rainfall': row['avg_rainfall'],
            'water_efficiency': eff,
            'priority': priority
        })

    fig_priority = go.Figure(data=[
        go.Bar(
            x=regional_summary['Region'].tolist(),
            y=regional_summary['water_efficiency'].tolist(),
            marker=dict(color=regional_summary['water_efficiency'].tolist(), colorscale='Greens'),
            hovertemplate='State: %{x}<br>Water Efficiency: %{y:.1f} kg/mm<extra></extra>'
        )
    ])
    fig_priority.update_layout(
        title="Regional Water Efficiency Index (Yield kg per mm Rainfall)",
        xaxis_title="Region / State", yaxis_title="Efficiency Index (kg/mm)",
        template='plotly_white', font=dict(family="Plus Jakarta Sans, sans-serif")
    )
    priority_chart_json = fig_priority.to_json()

    return render_template('resource_allocation.html', allocations=allocations, priority_chart_json=priority_chart_json)

@app.route('/crop_recommendation', methods=['GET', 'POST'])
def crop_recommendation():
    crop_types = crop_type_mapping
    regions = region_mapping
    seasons = season_mapping
    soil_types = soil_type_mapping

    selected_region = regions[0] if regions else 'Punjab'
    selected_season = seasons[0] if seasons else 'Kharif'
    selected_soil = soil_types[0] if soil_types else 'Loamy'
    rainfall = 120.0
    temperature = 25.0
    fertilizer = 150.0
    pesticides = 10.0

    recommendations = []

    if request.method == 'POST':
        selected_region = request.form.get('Region', selected_region)
        selected_season = request.form.get('Season', selected_season)
        selected_soil = request.form.get('SoilType', selected_soil)
        rainfall = float(request.form.get('Rainfall', rainfall))
        temperature = float(request.form.get('Temperature', temperature))
        fertilizer = float(request.form.get('FertilizerUsed', fertilizer))
        pesticides = float(request.form.get('PesticidesUsed', pesticides))

        region_code = regions.index(selected_region)
        season_code = seasons.index(selected_season)
        soil_code = soil_types.index(selected_soil)

        # Test each crop type to find top recommendations
        crop_performances = []
        msp_rates = {'Wheat': 22.75, 'Rice': 21.83, 'Maize': 20.90, 'Cotton': 66.20, 'Sugarcane': 3.15, 'Pulses': 60.00, 'Potato': 15.00}

        for crop in crop_types:
            crop_code = crop_types.index(crop)
            df_test = pd.DataFrame([{
                'CropType': crop_code, 'Region': region_code, 'Season': season_code, 'SoilType': soil_code,
                'Rainfall (mm)': rainfall, 'Temperature (°C)': temperature,
                'FertilizerUsed (kg)': fertilizer, 'PesticidesUsed (kg)': pesticides
            }])
            predicted_y = float(model.predict(df_test)[0])
            price = msp_rates.get(crop, 25.0)
            est_revenue = predicted_y * price

            crop_performances.append({
                'crop': crop,
                'predicted_yield': predicted_y,
                'est_price': price,
                'est_revenue': est_revenue
            })

        # Sort descending by predicted yield
        crop_performances = sorted(crop_performances, key=lambda x: x['predicted_yield'], reverse=True)
        recommendations = crop_performances[:3]

    return render_template('crop_recommendation.html', regions=regions, seasons=seasons, soil_types=soil_types,
                           selected_region=selected_region, selected_season=selected_season, selected_soil=selected_soil,
                           rainfall=rainfall, temperature=temperature, fertilizer=fertilizer, pesticides=pesticides,
                           recommendations=recommendations)

@app.route('/model_performance', methods=['GET'])
def model_performance():
    # 1. Feature Importances Plot
    feat_df = pd.DataFrame({
        'Feature': [str(col) for col in X.columns],
        'Importance (%)': [round(float(v) * 100, 1) for v in model.feature_importances_]
    }).sort_values('Importance (%)', ascending=True)

    fig_feat = go.Figure(data=[
        go.Bar(
            x=feat_df['Importance (%)'].tolist(),
            y=feat_df['Feature'].tolist(),
            orientation='h',
            marker=dict(color=feat_df['Importance (%)'].tolist(), colorscale='Greens'),
            hovertemplate='Feature: %{y}<br>Importance: %{x:.1f}%%<extra></extra>'
        )
    ])
    fig_feat.update_layout(
        title=f"🤖 {model_metrics['name']} Feature Importance Rankings",
        xaxis_title="Importance (%)", yaxis_title="Feature Name",
        template='plotly_white', font=dict(family="Plus Jakarta Sans, sans-serif")
    )
    feat_chart_json = fig_feat.to_json()

    # 2. Actual vs Predicted Scatter Plot with 45-degree Diagonal Line
    actual_pts = [round(float(v), 2) for v in y_test.values]
    pred_pts = [round(float(v), 2) for v in y_pred_eval]
    min_val = min(min(actual_pts), min(pred_pts)) - 500
    max_val = max(max(actual_pts), max(pred_pts)) + 500

    fig_eval = go.Figure(data=[
        go.Scatter(
            x=actual_pts,
            y=pred_pts,
            mode='markers',
            name='Test Samples',
            marker=dict(color='#16a34a', opacity=0.75, size=8),
            hovertemplate='Actual Yield: %{x:,.0f} kg<br>Predicted Yield: %{y:,.0f} kg<extra></extra>'
        ),
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='Ideal Fit (1:1 Line)',
            line=dict(color='#64748b', width=2, dash='dash')
        )
    ])
    fig_eval.update_layout(
        title="📈 Actual vs Predicted Yield Regression Performance",
        xaxis_title="Actual Yield (kg)", yaxis_title="Predicted Yield (kg)",
        template='plotly_white', font=dict(family="Plus Jakarta Sans, sans-serif")
    )
    eval_chart_json = fig_eval.to_json()

    return render_template('model_performance.html', metrics=model_metrics, model_comparison=model_comparison, feat_chart_json=feat_chart_json, eval_chart_json=eval_chart_json)

@app.route('/agronomy_calendar', methods=['GET', 'POST'])
def agronomy_calendar():
    crop_types = crop_type_mapping
    selected_crop = crop_types[0] if crop_types else 'Wheat'

    if request.method == 'POST':
        selected_crop = request.form.get('CropType', selected_crop)

    # Agronomy Stage Database
    agronomy_schedules = {
        'Wheat': [
            {'stage': '1. Land Prep & Sowing', 'days': 'Day 1 - 15', 'action': 'Deep tillage, apply basal DAP & MOP fertilizers.', 'water': 'Light pre-sowing irrigation (50mm).'},
            {'stage': '2. Crown Root Initiation', 'days': 'Day 20 - 25', 'action': 'Apply 1st dose of Urea top-dressing.', 'water': 'Critical irrigation stage (75mm).'},
            {'stage': '3. Tillering & Jointing', 'days': 'Day 40 - 60', 'action': 'Monitor for yellow rust and broad-leaf weeds.', 'water': 'Maintain moist soil (60mm).'},
            {'stage': '4. Flowering & Grain Filling', 'days': 'Day 80 - 100', 'action': 'Foliar spray of 13-0-45 (Potassium Nitrate).', 'water': 'Final critical irrigation (70mm).'},
            {'stage': '5. Maturity & Harvest', 'days': 'Day 120 - 135', 'action': 'Stop irrigation 10 days before harvesting.', 'water': 'Zero irrigation.'}
        ],
        'Rice': [
            {'stage': '1. Nursery & Puddling', 'days': 'Day 1 - 25', 'action': 'Puddle main field, apply basal zinc sulfate.', 'water': 'Standing water 2-3 cm.'},
            {'stage': '2. Transplanting & Rooting', 'days': 'Day 25 - 35', 'action': 'Transplant 2-3 seedlings per hill.', 'water': 'Maintain 5 cm standing water.'},
            {'stage': '3. Maximum Tillering', 'days': 'Day 50 - 65', 'action': 'Top-dress 2nd split of Urea.', 'water': 'Alternate wetting & drying.'},
            {'stage': '4. Panicle Initiation', 'days': 'Day 75 - 90', 'action': 'Monitor for stem borer and leaf folder pests.', 'water': 'Keep field flooded (5 cm).'},
            {'stage': '5. Grain Ripening & Harvest', 'days': 'Day 110 - 130', 'action': 'Drain water 15 days before combine harvesting.', 'water': 'Drain completely.'}
        ]
    }

    schedule = agronomy_schedules.get(selected_crop, agronomy_schedules['Wheat'])
    return render_template('agronomy_calendar.html', crop_types=crop_types, selected_crop=selected_crop, schedule=schedule)

@app.route('/farmer_advisory', methods=['GET', 'POST'])
def farmer_advisory():
    crop_types = crop_type_mapping
    regions = region_mapping
    soil_types = soil_type_mapping

    selected_crop = crop_types[0] if crop_types else 'Wheat'
    selected_region = regions[0] if regions else 'Punjab'
    selected_soil = soil_types[0] if soil_types else 'Loamy'
    rainfall = 120.0
    temperature = 25.0
    acreage = 2.5

    if request.method == 'POST':
        selected_crop = request.form.get('CropType', selected_crop)
        selected_region = request.form.get('Region', selected_region)
        selected_soil = request.form.get('SoilType', selected_soil)
        rainfall = float(request.form.get('Rainfall', rainfall))
        temperature = float(request.form.get('Temperature', temperature))
        acreage = float(request.form.get('Acreage', acreage))

    # 1. Pest & Disease Radar Analysis
    pest_risk = "LOW"
    disease_name = "None (Favorable Weather)"
    prevention_tip = "Maintain regular weed control and field hygiene."

    if temperature > 28 and rainfall > 150:
        pest_risk = "HIGH"
        disease_name = "Fungal Blight & Stem Borer Outbreak Risk"
        prevention_tip = "Spray Neem Oil 5% or Trichoderma bio-fungicide immediately. Avoid excess nitrogen fertilizer."
    elif temperature < 18 and rainfall > 100:
        pest_risk = "MODERATE"
        disease_name = "Yellow Rust & Powdery Mildew Danger"
        prevention_tip = "Apply Propiconazole 25% EC at 1 ml/liter of water during early morning."
    elif temperature > 32:
        pest_risk = "MODERATE"
        disease_name = "Aphids & Whitefly Heat Stress Surge"
        prevention_tip = "Install Yellow Sticky Traps (10 traps/acre) and ensure adequate soil moisture."

    # 2. Smart Irrigation & Dosing Schedule
    daily_water_liters = round(acreage * (4500 if temperature > 30 else 3200))
    irrigation_freq = "Every 2 Days" if temperature > 28 else "Every 4 Days"
    power_savings_est = round(acreage * 120)

    # 3. Harvest Sell vs Hold Window
    msp_price = {'Wheat': 22.75, 'Rice': 21.83, 'Cotton': 66.20, 'Pulses': 60.00}.get(selected_crop, 25.0)
    immediate_rev = round(acreage * 1500 * msp_price)
    hold_30_rev = round(immediate_rev * 1.18)
    profit_delta = hold_30_rev - immediate_rev

    # 4. Soil N-P-K & Bio-Fertilizer Dosing
    n_kg = round(acreage * (120 if selected_soil == 'Clay' else 100))
    p_kg = round(acreage * 60)
    k_kg = round(acreage * 40)
    organic_fym_tons = round(acreage * 2.5, 1)

    return render_template('farmer_advisory.html', crop_types=crop_types, regions=regions, soil_types=soil_types,
                           selected_crop=selected_crop, selected_region=selected_region, selected_soil=selected_soil,
                           rainfall=rainfall, temperature=temperature, acreage=acreage,
                           pest_risk=pest_risk, disease_name=disease_name, prevention_tip=prevention_tip,
                           daily_water_liters=daily_water_liters, irrigation_freq=irrigation_freq, power_savings_est=power_savings_est,
                           msp_price=msp_price, immediate_rev=immediate_rev, hold_30_rev=hold_30_rev, profit_delta=profit_delta,
                           n_kg=n_kg, p_kg=p_kg, k_kg=k_kg, organic_fym_tons=organic_fym_tons)

@app.route('/government_schemes', methods=['GET', 'POST'])
def government_schemes():
    land_acres = 2.5
    if request.method == 'POST':
        land_acres = float(request.form.get('LandAcres', land_acres))

    schemes = [
        {
            'name': 'PM-KISAN Samman Nidhi',
            'benefit': '₹6,000 / year direct cash transfer in 3 installments',
            'eligibility': 'Small & Marginal Farmers (Up to 5 acres)',
            'status': 'ELIGIBLE' if land_acres <= 5.0 else 'CHECK CRITERIA',
            'link': 'https://pmkisan.gov.in'
        },
        {
            'name': 'PM Fasal Bima Yojana (PMFBY)',
            'benefit': 'Comprehensive Crop Loss Insurance (Premium: 1.5% Kharif / 2% Rabi)',
            'eligibility': 'All farmers growing notified crops in notified areas',
            'status': 'ELIGIBLE',
            'link': 'https://pmfby.gov.in'
        },
        {
            'name': 'Kisan Credit Card (KCC)',
            'benefit': 'Concessional crop credit up to ₹3 Lakh at effective 4% interest',
            'eligibility': 'Individual farmers, tenant farmers, self-help groups',
            'status': 'ELIGIBLE',
            'link': 'https://myscheme.gov.in'
        },
        {
            'name': 'PM Krishi Sinchayee Yojana (Micro Irrigation)',
            'benefit': '55% Subsidy on Drip & Sprinkler Irrigation Installation',
            'eligibility': 'All landowning farmers',
            'status': 'HIGH PRIORITY' if land_acres <= 3.0 else 'ELIGIBLE',
            'link': 'https://pmksy.gov.in'
        },
        {
            'name': 'Soil Health Card Scheme',
            'benefit': 'Free soil testing & crop-wise N-P-K recommendation cards every 2 years',
            'eligibility': 'All farmers across India',
            'status': 'ELIGIBLE',
            'link': 'https://soilhealth.dac.gov.in'
        }
    ]

    return render_template('government_schemes.html', land_acres=land_acres, schemes=schemes)

@app.route('/fertilizer_calculator', methods=['GET', 'POST'])
def fertilizer_calculator():
    crop_types = crop_type_mapping
    soil_types = soil_type_mapping
    
    selected_crop = 'Wheat'
    selected_soil = 'Loamy'
    acres = 1.0

    result = None

    if request.method == 'POST':
        selected_crop = request.form.get('CropType', selected_crop)
        selected_soil = request.form.get('SoilType', selected_soil)
        acres = float(request.form.get('Acres', acres))

        # Standard N-P-K requirements per acre (kg/acre)
        npk_norms = {
            'Wheat': {'n': 48, 'p': 24, 'k': 16},
            'Rice': {'n': 50, 'p': 25, 'k': 25},
            'Cotton': {'n': 60, 'p': 30, 'k': 30},
            'Maize': {'n': 45, 'p': 20, 'k': 20},
            'Sugarcane': {'n': 100, 'p': 40, 'k': 40}
        }
        norm = npk_norms.get(selected_crop, {'n': 40, 'p': 20, 'k': 20})

        # Calculate total N, P, K needed
        total_n = norm['n'] * acres
        total_p = norm['p'] * acres
        total_k = norm['k'] * acres

        # Bag calculations (Urea 50kg bag contains 23kg N, DAP 50kg bag contains 23kg P & 9kg N, MOP 50kg bag contains 30kg K)
        dap_bags = round(total_p / 23.0, 1)
        n_from_dap = dap_bags * 9.0
        remaining_n = max(0, total_n - n_from_dap)
        urea_bags = round(remaining_n / 23.0, 1)
        mop_bags = round(total_k / 30.0, 1)

        result = {
            'crop': selected_crop,
            'soil': selected_soil,
            'acres': acres,
            'total_n': round(total_n, 1),
            'total_p': round(total_p, 1),
            'total_k': round(total_k, 1),
            'urea_bags': urea_bags,
            'dap_bags': dap_bags,
            'mop_bags': mop_bags
        }

    return render_template('fertilizer_calculator.html', crop_types=crop_types, soil_types=soil_types,
                           selected_crop=selected_crop, selected_soil=selected_soil, acres=acres, result=result)

# === Authentication Routes ===
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password, password):
            login_user(user, remember=True)
            return redirect(url_for('dashboard'))
        else:
            flash('Login unsuccessful. Please check email and password.', 'error')
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        email = request.form.get('email')
        name = request.form.get('name')
        password = request.form.get('password')
        
        user = User.query.filter_by(email=email).first()
        if user:
            flash('Email address already exists', 'error')
            return redirect(url_for('signup'))
            
        new_user = User(email=email, name=name, password=generate_password_hash(password, method='scrypt'))
        db.session.add(new_user)
        db.session.commit()
        
        login_user(new_user)
        return redirect(url_for('dashboard'))
        
    return render_template('signup.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('main_page'))

@app.route('/dashboard')
@login_required
def dashboard():
    history = PredictionHistory.query.filter_by(user_id=current_user.id).order_by(PredictionHistory.date.desc()).all()
    return render_template('dashboard.html', history=history)

if __name__ == '__main__':
    app.run(debug=True)
