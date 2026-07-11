# ✈️ Flight Fare Prediction Using Machine Learning

Predicting flight ticket prices based on airline, route, duration, number of stops, and travel dates using regression models.

## 📌 Overview

Flight ticket prices are highly dynamic and fluctuate depending on several factors such as airline, travel date, route, and number of stops. This project analyzes flight booking data and builds machine learning models that predict ticket prices, helping travelers plan journeys and airlines optimize pricing strategies.

## 📊 Dataset

- **Records:** 10,683
- **Features:** 11 (Airline, Date_of_Journey, Source, Destination, Route, Dep_Time, Arrival_Time, Duration, Total_Stops, Additional_Info, Price)
- **Target variable:** `Price`

> Note: The raw dataset (`Flight_Fare.csv`) is not included in this repo. Download it separately (e.g. from Kaggle's "Flight Fare Prediction" dataset) and place it in the project root before running the notebook.

## 🛠️ Tech Stack

- Python
- pandas, numpy — data handling
- matplotlib, seaborn — visualization
- scikit-learn — machine learning models

## 🔍 Project Workflow

1. **Data Loading & Cleaning** — Load CSV, check shape/dtypes, handle missing values (`dropna`).
2. **Feature Engineering**
   - Split `Date_of_Journey` into `Journey_day` / `Journey_month`
   - Split `Dep_Time` into `Dep_hour` / `Dep_min`
   - Split `Arrival_Time` into `Arrival_hour` / `Arrival_min`
   - Convert `Duration` into `Duration_hours` / `Duration_mins`
3. **Exploratory Data Analysis (EDA)** — Price distribution, Airline/Source/Destination vs Price, Total Stops vs Price, Journey Month vs Price, correlation heatmap.
4. **Encoding** — One-hot encoding of categorical variables (`pd.get_dummies`).
5. **Train/Test Split** — 80% train / 20% test.
6. **Modeling** — Linear Regression, Decision Tree Regressor, Random Forest Regressor.
7. **Evaluation** — MAE, MSE, R² Score.
8. **Feature Importance** — Identify top drivers of flight price using Random Forest.

## 📈 Model Performance

| Model | MAE | MSE | R² Score |
|---|---|---|---|
| Linear Regression | 1533.07 | 5,335,712.85 | 0.7525 |
| Decision Tree Regressor | 646.66 | 3,202,311.52 | 0.8515 |
| **Random Forest Regressor** | **610.83** | **2,598,390.26** | **0.8795** |

**Best Model: Random Forest Regressor** — it combines multiple decision trees, reducing overfitting and improving prediction stability, and achieved the highest R² score with the lowest prediction errors.

### Top Features Influencing Price
Based on Random Forest feature importance: `Duration_hours`, `Journey_day`, `Additional_Info_In-flight meal not included`, `Airline_Jet Airways`, `Airline_Jet Airways Business`, `Journey_month`, `Total_Stops_2 stops`, `Arrival_hour`, and specific `Route` dummies.

## 🚧 Challenges Faced

1. Parsing/converting date and time string columns into numerical features.
2. Splitting free-text `Duration` values (e.g. "2h 50m") into numeric hours/minutes.
3. One-hot encoding high-cardinality categorical columns (Airline, Source, Destination).
4. Removing noisy/redundant columns (`Route`, `Additional_Info`).
5. Comparing multiple models to select the best performer.
6. Interpreting feature importance to understand price drivers.

## 🔮 Future Improvements

- Use more advanced models such as XGBoost or Gradient Boosting to improve accuracy.
- Use larger and real-time flight datasets.
- Perform hyperparameter tuning.
- Deploy the model as a web app for real-time fare prediction.

## 📂 Repository Structure

```
flight-fare-prediction/
├── flight_fare_prediction.ipynb   # Main notebook: EDA + modeling
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
└── .gitignore
```

## 🚀 Getting Started

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/flight-fare-prediction.git
cd flight-fare-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add the dataset (Flight_Fare.csv) to the project root

# 4. Launch the notebook
jupyter notebook flight_fare_prediction.ipynb
```

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
