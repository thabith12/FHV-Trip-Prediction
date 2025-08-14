from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from datetime import datetime

app = Flask(__name__)

# Load and prepare the data (this would normally be in a separate data preparation file)
df = pd.read_csv('other-FHV-services_jan-aug-2015.csv')
df['Number of Trips'] = df['Number of Trips'].str.replace(',', '').str.strip().astype(int)
df['Number of Vehicles'] = df['Number of Vehicles'].str.replace('-', '0').str.strip().astype(int)
df['Pick Up Date'] = pd.to_datetime(df['Pick Up Date'])
df['Month'] = df['Pick Up Date'].dt.month
df['DayOfWeek'] = df['Pick Up Date'].dt.dayofweek
df['Trips per Vehicle'] = df['Number of Trips'] / df['Number of Vehicles']

# Train the model (for simplicity, we'll use one base as in your example)
base_to_model = 'B00887'  # DIAL 7 CAR & LIMOUSINE SERVICE INC.
base_data = df[df['Base Number'] == base_to_model].copy()
base_data['DayOfYear'] = base_data['Pick Up Date'].dt.dayofyear

X = base_data[['DayOfYear', 'DayOfWeek']]
y = base_data['Number of Trips']

model = LinearRegression()
model.fit(X, y)

@app.route('/')
def home():
    # Get unique base names for dropdown
    unique_bases = df[['Base Number', 'Base Name']].drop_duplicates().values.tolist()
    return render_template('index.html', bases=unique_bases)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Parse input date
        input_date = datetime.strptime(data['date'], '%Y-%m-%d')
        day_of_year = input_date.timetuple().tm_yday
        day_of_week = input_date.weekday()  # Monday=0, Sunday=6
        
        # Make prediction
        prediction = model.predict([[day_of_year, day_of_week]])
        
        return jsonify({
            'status': 'success',
            'prediction': round(prediction[0], 2),
            'date': input_date.strftime('%Y-%m-%d'),
            'day_of_week': ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'][day_of_week]
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

if __name__ == '__main__':
    app.run(debug=True)