# === Import necessary libraries ===
from flask import Flask, render_template, request, redirect, url_for, flash
import pandas as pd
import numpy as np
import joblib
import os
import json

# Advanced Features Imports
import plotly
import plotly.express as px
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from sklearn.linear_model import LinearRegression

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
    # Relationship to history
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

# Create Database Tables
with app.app_context():
    db.create_all()

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# === Load the dataset and Train Model ===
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

model = LinearRegression()
model.fit(X, y)

model_filename = 'inventory_prediction_model.pkl'
if not os.path.exists(model_filename):
    joblib.dump(model, model_filename)

# === Helper Function: Generate Interactive Plotly Charts ===
def generate_plotly_charts(category):
    prediction_data = X.copy()
    prediction_data[category] = prediction_data[category] + 1
    prediction = model.predict(prediction_data).tolist()

    plots = []
    descriptions = []

    # Plot 1: Inventory vs Rainfall
    fig1 = px.scatter(data, x='Rainfall (mm)', y='InventoryLevel (kg)', title='Inventory vs Rainfall',
                      trendline="ols", color_discrete_sequence=['#4CAF50'])
    plots.append(json.dumps(fig1, cls=plotly.utils.PlotlyJSONEncoder))
    descriptions.append("This interactive plot shows how rainfall impacts inventory levels. Hover over points for details.")

    # Plot 2: Inventory vs Temperature
    fig2 = px.scatter(data, x='Temperature (°C)', y='InventoryLevel (kg)', title='Inventory vs Temperature',
                      trendline="ols", color_discrete_sequence=['#ff9800'])
    plots.append(json.dumps(fig2, cls=plotly.utils.PlotlyJSONEncoder))
    descriptions.append("This interactive plot shows the relationship between temperature and inventory.")

    # Plot 3: Demand Forecast vs Inventory
    fig3 = px.line(data.sort_values('DemandForecast (kg)'), x='DemandForecast (kg)', y='InventoryLevel (kg)', 
                   title='Demand Forecast vs Inventory', markers=True)
    plots.append(json.dumps(fig3, cls=plotly.utils.PlotlyJSONEncoder))
    descriptions.append("This interactive line graph shows how inventory corresponds with forecasted demand.")

    return plots, descriptions, prediction

# === Helper Function: AI Recommendations ===
def analyze_recommendations(crop_type, soil_type, rainfall, temperature):
    recs = []
    # Simple rule-based recommendations for demonstration
    if rainfall < 50:
        recs.append("⚠️ Low Rainfall Detected: Ensure highly efficient drip irrigation is active to prevent yield loss.")
    if temperature > 35:
        recs.append("🔥 High Heat: Apply anti-transpirants to reduce water loss from leaves and monitor for heat stress.")
    
    # Fertilizer based on soil
    if 'Sandy' in soil_type:
        recs.append("🧪 Soil Type (Sandy): Requires frequent, light applications of Nitrogen fertilizer to prevent leaching.")
    elif 'Clay' in soil_type:
        recs.append("🧪 Soil Type (Clay): High nutrient retention. Use standard NPK dosage, avoid over-fertilizing.")
    else:
        recs.append("🧪 Soil Analysis: Maintain balanced NPK application based on regular seasonal soil tests.")
        
    return recs

# === Routes ===

@app.route('/')
def main_page():
    return render_template('main_page.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    category = None
    plotsJSON = []
    plot_descriptions = []
    prediction = None

    if request.method == 'POST':
        category = request.form.get('category')
        if category:
            plotsJSON, plot_descriptions, prediction = generate_plotly_charts(category)

    return render_template('index.html', plotsJSON=plotsJSON,
                           plot_descriptions=plot_descriptions,
                           category=category, prediction=prediction)

@app.route('/stock_management', methods=['GET'])
def stock_management():
    model_sm = joblib.load(model_filename)
    prediction = model_sm.predict(X)
    
    # Generate Plotly Chart for Stock
    fig = px.scatter(x=data['DemandForecast (kg)'], y=data['InventoryLevel (kg)'], 
                     title="Stock Overview: Demand vs Inventory",
                     labels={'x':'Demand Forecast (kg)', 'y':'Inventory Level (kg)'},
                     color=data['CropType'].astype(str))
    stock_plot_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

    insights = []
    low_inventory_items = data[data['InventoryLevel (kg)'] < data['DemandForecast (kg)']]
    if not low_inventory_items.empty:
        insights.append(f"{len(low_inventory_items)} items are currently running low compared to forecasted demand.")
    else:
        insights.append("All items have sufficient stock compared to forecasted demand.")

    return render_template('stock_management.html', stock_plot_json=stock_plot_json, insights=insights)

@app.route('/custom_prediction', methods=['GET', 'POST'])
def custom_prediction():
    prediction = None
    demand = None
    stock_status = None
    error_message = None
    recommendations = []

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

            crop_type_code = crop_types.index(crop_type)
            region_code = regions.index(region)
            season_code = seasons.index(season)
            soil_type_code = soil_types.index(soil_type)

            prediction_data = np.array([[crop_type_code, region_code, season_code, soil_type_code,
                                         rainfall, temperature, fertilizer_used, pesticides_used]])
            prediction = model.predict(prediction_data)[0]

            demand = (rainfall * 1.5) + (temperature * 2)

            if prediction < demand:
                stock_status = "Understock"
            elif prediction > demand:
                stock_status = "Overstock"
            else:
                stock_status = "Optimal Stock"
            
            recommendations = analyze_recommendations(crop_type, soil_type, rainfall, temperature)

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
                           recommendations=recommendations)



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
