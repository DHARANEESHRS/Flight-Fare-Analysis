
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# 1. Load dataset
df = pd.read_excel("Flight_Fare.xlsx")


# 2. Clean missing values
df = df.dropna(subset=["Route", "Total_Stops"]).reset_index(drop=True)


# 3. Feature engineering: journey date
df["Date_of_Journey"] = pd.to_datetime(
    df["Date_of_Journey"],
    format="%d/%m/%Y"
)

df["Journey_Day"] = df["Date_of_Journey"].dt.day
df["Journey_Month"] = df["Date_of_Journey"].dt.month
df["Journey_Weekday"] = df["Date_of_Journey"].dt.day_name()


# 4. Feature engineering: departure time
df["Dep_Hour"] = pd.to_datetime(
    df["Dep_Time"], format="%H:%M"
).dt.hour

df["Dep_Minute"] = pd.to_datetime(
    df["Dep_Time"], format="%H:%M"
).dt.minute


# 5. Feature engineering: arrival time
arrival_clean = df["Arrival_Time"].str.split(" ").str[0]

df["Arrival_Hour"] = pd.to_datetime(
    arrival_clean, format="%H:%M"
).dt.hour

df["Arrival_Minute"] = pd.to_datetime(
    arrival_clean, format="%H:%M"
).dt.minute


# 6. Convert duration into minutes
def duration_to_minutes(dur):
    h, m = 0, 0

    parts = dur.strip().split()

    for p in parts:
        if "h" in p:
            h = int(p.replace("h", ""))
        elif "m" in p:
            m = int(p.replace("m", ""))

    return h * 60 + m


df["Duration_Minutes"] = df["Duration"].apply(duration_to_minutes)


# 7. Encode number of stops
stops_map = {
    "non-stop": 0,
    "1 stop": 1,
    "2 stops": 2,
    "3 stops": 3,
    "4 stops": 4
}

df["Stops_Encoded"] = df["Total_Stops"].map(stops_map)


# 8. Derive route legs
df["Route_Legs"] = df["Route"].apply(
    lambda r: len(r.split("→"))
)


# 9. Normalize categorical values
df["Destination"] = df["Destination"].replace(
    {"New Delhi": "Delhi"}
)

df["Additional_Info"] = df["Additional_Info"].replace(
    {"No Info": "No info"}
)


# 10. Prepare model dataset
model_df = df.drop(
    columns=[
        "Date_of_Journey",
        "Dep_Time",
        "Arrival_Time",
        "Duration",
        "Route",
        "Total_Stops"
    ]
)

categorical_cols = [
    "Airline",
    "Source",
    "Destination",
    "Additional_Info",
    "Journey_Weekday"
]

model_df = pd.get_dummies(
    model_df,
    columns=categorical_cols,
    drop_first=True
)


# 11. Separate features and target
X = model_df.drop(columns=["Price"])
y = model_df["Price"]

# Preserve the exact training feature order for the app
feature_columns = X.columns.tolist()


# 12. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# 13. Train Random Forest
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)


# 14. Evaluate model
predictions = model.predict(X_test)

print("Model Evaluation")
print("----------------")
print("R2 Score:", r2_score(y_test, predictions))
print("MAE:", mean_absolute_error(y_test, predictions))
print("RMSE:", mean_squared_error(y_test, predictions) ** 0.5)


# 15. Save model and feature columns
Path("model").mkdir(exist_ok=True)

joblib.dump(
    {
        "model": model,
        "feature_columns": feature_columns
    },
    "model/flight_fare_model.pkl"
)

print("\nModel saved successfully!")
