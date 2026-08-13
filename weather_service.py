import os
import json
import urllib.request
import datetime

# Regional Baseline Data (Empirical Fallbacks)
REGIONAL_CLIMATE_BASELINES = {
    'Punjab': {'temp': 24.5, 'humidity': 62, 'rainfall': 115.0, 'condition': 'Sunny / Clear', 'wind': 12.5},
    'Haryana': {'temp': 25.2, 'humidity': 58, 'rainfall': 108.0, 'condition': 'Partly Cloudy', 'wind': 14.0},
    'Uttar Pradesh': {'temp': 26.8, 'humidity': 65, 'rainfall': 130.0, 'condition': 'Humid', 'wind': 10.2},
    'Maharashtra': {'temp': 28.5, 'humidity': 72, 'rainfall': 185.0, 'condition': 'Moderate Rain', 'wind': 18.0},
    'Madhya Pradesh': {'temp': 27.0, 'humidity': 60, 'rainfall': 120.0, 'condition': 'Clear Sky', 'wind': 11.5},
    'Rajasthan': {'temp': 32.1, 'humidity': 42, 'rainfall': 45.0, 'condition': 'Hot / Arid', 'wind': 16.5},
    'Gujarat': {'temp': 29.4, 'humidity': 68, 'rainfall': 95.0, 'condition': 'Breezy', 'wind': 21.0},
    'Karnataka': {'temp': 26.1, 'humidity': 70, 'rainfall': 140.0, 'condition': 'Light Drizzle', 'wind': 15.0},
    'Tamil Nadu': {'temp': 30.2, 'humidity': 75, 'rainfall': 160.0, 'condition': 'Tropical Warm', 'wind': 17.2},
    'Andhra Pradesh': {'temp': 29.8, 'humidity': 71, 'rainfall': 150.0, 'condition': 'Partly Cloudy', 'wind': 16.0},
    'West Bengal': {'temp': 28.0, 'humidity': 82, 'rainfall': 210.0, 'condition': 'Monsoon Showers', 'wind': 13.8},
    'Bihar': {'temp': 26.5, 'humidity': 74, 'rainfall': 145.0, 'condition': 'Overcast', 'wind': 9.5},
    'Odisha': {'temp': 28.9, 'humidity': 78, 'rainfall': 190.0, 'condition': 'Coastal Breeze', 'wind': 19.5},
    'Assam': {'temp': 24.0, 'humidity': 85, 'rainfall': 280.0, 'condition': 'Heavy Rain', 'wind': 8.0},
    'Kerala': {'temp': 27.5, 'humidity': 84, 'rainfall': 295.0, 'condition': 'Tropical Rain', 'wind': 20.5},
    'Telangana': {'temp': 28.2, 'humidity': 64, 'rainfall': 110.0, 'condition': 'Sunny', 'wind': 12.0}
}

def get_weather_forecast(region_name='Punjab'):
    """
    Service Layer: Fetches real-time weather data if OPENWEATHER_API_KEY is available,
    otherwise gracefully falls back to empirical regional climate baselines.
    """
    api_key = os.environ.get('OPENWEATHER_API_KEY')
    
    if api_key:
        try:
            url = f"https://api.openweathermap.org/data/2.5/weather?q={region_name},IN&appid={api_key}&units=metric"
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=3) as response:
                if response.status == 200:
                    data = json.loads(response.read().decode('utf-8'))
                    return {
                        'region': region_name,
                        'temp': round(data['main']['temp'], 1),
                        'humidity': data['main']['humidity'],
                        'rainfall': round(data.get('rain', {}).get('1h', 0.0) * 24, 1),
                        'condition': data['weather'][0]['description'].title(),
                        'wind': round(data['wind']['speed'] * 3.6, 1),
                        'source': 'Live OpenWeather API',
                        'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    }
        except Exception:
            pass

    # Graceful Fallback
    baseline = REGIONAL_CLIMATE_BASELINES.get(region_name, REGIONAL_CLIMATE_BASELINES['Punjab'])
    return {
        'region': region_name,
        'temp': baseline['temp'],
        'humidity': baseline['humidity'],
        'rainfall': baseline['rainfall'],
        'condition': baseline['condition'],
        'wind': baseline['wind'],
        'source': 'Cached Regional Climate Baseline',
        'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
