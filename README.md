# ✈️ Flight Fare Prediction

A Machine Learning web application that predicts flight ticket fares based on flight details such as airline, source, destination, journey date, departure time, arrival time, duration, and number of stops.

The application uses a **Random Forest Regressor** trained on historical flight fare data and provides predictions through an interactive Streamlit interface.

## 🚀 Live Demo

[Open Flight Fare Predictor](https://flight-fare-analysisgit-38ny7ebofcaet7vrntkfdt.streamlit.app/)

## 🎯 Project Objectives

- Analyze historical flight fare data.
- Perform data cleaning and preprocessing.
- Extract meaningful features from journey dates, times, and duration.
- Train a machine learning regression model.
- Build an interactive web application for fare prediction.
- Deploy the application using Streamlit Community Cloud.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit

## 🤖 Machine Learning Model

**Algorithm:** Random Forest Regressor

The model was trained using historical flight data after preprocessing and feature engineering. Categorical variables were converted using One-Hot Encoding.

### Model Evaluation

| Metric | Result |
|---|---:|
| R² Score | 0.9012 |
| MAE | ₹622.46 |
| RMSE | ₹1,459.63 |

## 📁 Project Structure

```text
flight-fare-prediction/
│
├── app.py
├── train_model.py
├── requirements.txt
├── model/
│   └── flight_fare_model.pkl
├── .gitignore
└── README.md
```

## 💻 Run Locally

1. Clone the repository:

```bash
git clone https://github.com/DHARANEESHRS/Flight-Fare-Analysis.git
```

2. Navigate to the project directory:

```bash
cd Flight-Fare-Analysis
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

## ⚠️ Disclaimer

This project is an educational machine learning demonstration trained on historical 2019 flight data. Predictions are estimates and do not represent current airline prices or actual booking quotes.