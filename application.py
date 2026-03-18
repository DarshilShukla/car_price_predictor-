"""
Car Price Predictor - Flask Web Application
"""
import pandas as pd
import numpy as np
import pickle
from flask import Flask, render_template, request

app = Flask(__name__)

# Load model and cleaned data
model = pickle.load(open('models/LinearRegressionModel.pkl', 'rb'))
car_data = pd.read_csv('data/Cleaned_Car_data.csv')

# Extract unique values for dropdowns
companies = sorted(car_data['company'].unique())
car_names = sorted(car_data['name'].unique())
years = sorted(car_data['year'].unique(), reverse=True)
fuel_types = car_data['fuel_type'].unique().tolist()


@app.route('/')
def index():
    return render_template(
        'index.html',
        companies=companies,
        car_names=car_names,
        years=years,
        fuel_types=fuel_types
    )


@app.route('/predict', methods=['POST'])
def predict():
    try:
        name = request.form.get('car_name')
        company = request.form.get('company')
        year = int(request.form.get('year'))
        fuel_type = request.form.get('fuel_type')
        kms_driven = int(request.form.get('kms_driven'))

        input_df = pd.DataFrame(
            columns=['name', 'company', 'year', 'kms_driven', 'fuel_type'],
            data=[[name, company, year, kms_driven, fuel_type]]
        )

        prediction = model.predict(input_df)
        predicted_price = abs(int(prediction[0]))

        return render_template(
            'index.html',
            companies=companies,
            car_names=car_names,
            years=years,
            fuel_types=fuel_types,
            prediction=f"₹{predicted_price:,}"
        )
    except Exception as e:
        return render_template(
            'index.html',
            companies=companies,
            car_names=car_names,
            years=years,
            fuel_types=fuel_types,
            prediction=f"Error: {str(e)}"
        )


if __name__ == '__main__':
    app.run(debug=True)
