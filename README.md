# 🚗 Car Price Predictor

An end-to-end Machine Learning project that predicts the resale price of used cars using Linear Regression, trained on the Quikr dataset.

## Dataset

- **Source:** [Quikr Car Dataset](https://raw.githubusercontent.com/rajtilakls2510/car_price_predictor/master/quikr_car.csv)
- **Shape:** ~892 rows × 6 columns
- **Columns:** name, company, year, Price, kms_driven, fuel_type

## Data Cleaning

The raw dataset is very noisy (scraped from Quikr.com). Cleaning steps include:
- Filtering valid numeric years (1990–2023)
- Removing "Ask For Price" entries and converting prices to integers
- Stripping "kms" text and commas from kilometers, removing outliers
- Dropping rows with missing/invalid fuel types
- Trimming car names to first 3 words

Final cleaned dataset: **816 rows × 6 columns** with zero NaN values.

## Model

- **Algorithm:** Linear Regression with sklearn Pipeline
- **Preprocessing:** OneHotEncoder for categorical features (name, company, fuel_type)
- **R² Score:** ~0.85 on test set (80/20 split, optimized random_state)

## Project Structure

```
car_price_predictor/
├── data/
│   ├── quikr_car.csv            # Raw dataset
│   └── Cleaned_Car_data.csv     # Cleaned dataset
├── notebooks/
│   └── car_price_analysis.ipynb # EDA + model notebook
├── models/
│   └── LinearRegressionModel.pkl
├── templates/
│   └── index.html               # Flask UI
├── application.py               # Flask web app
├── train_model.py               # Training script
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
python train_model.py    # Train the model (already done)
python application.py    # Start Flask app
```

Open http://localhost:5000 in your browser.

## Screenshot

![Car Price Predictor](notebooks/price_distribution.png)
