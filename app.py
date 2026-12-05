
from pathlib import Path
from datetime import date, time

import joblib
import pandas as pd
import streamlit as st


# ================================================
# 1. PAGE CONFIGURATION
# ================================================

st.set_page_config(
    page_title="Flight Fare Predictor",
    page_icon="✈️",
    layout="wide"
)


# ================================================
# 2. LOAD SAVED MODEL
# ================================================

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_model():

    artifact = joblib.load(
        BASE_DIR / "model" / "flight_fare_model.pkl"
    )

    return artifact["model"], artifact["feature_columns"]


model, feature_columns = load_model()


# ================================================
# SIDEBAR
# ================================================

with st.sidebar:

    st.title("✈️ FlightPredict")

    st.caption("Machine Learning Application")

    st.divider()

    st.markdown("### About this Project")

    st.write(
        "An interactive flight fare prediction "
        "application powered by a Random Forest "
        "Regression model."
    )

    st.divider()

    st.markdown("### Model Information")

    st.write("**Algorithm:** Random Forest Regressor")

    st.write("**Training Data:** Historical 2019 data")

    st.write("**Prediction:** Flight ticket fare")

    st.divider()

    st.markdown("### Technologies Used")

    st.write(
        "- Python\n"
        "- Pandas\n"
        "- Scikit-learn\n"
        "- Streamlit\n"
        "- Joblib"
    )

    st.divider()

    st.caption(
        "Developed as a Machine Learning project."
    )



# ================================================
# 3. CUSTOM CSS STYLING
# ================================================

st.markdown("""
<style>

    /* Main application */
    .stApp {
        background-color: #0B1220;
        color: #E6EDF7;
    }

    /* Main content area */
    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Headings */
    h1, h2, h3 {
        color: #E6EDF7 !important;
        font-weight: 700;
    }

    /* Normal text */
    p, label {
        color: #CBD5E1;
    }

    /* Containers */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #111C2E;
        border: 1px solid #26364D;
        border-radius: 12px;
        padding: 10px;
    }

    /* Input fields */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        background-color: #111C2E !important;
        border-color: #334155 !important;
        border-radius: 8px;
    }

    /* Input text */
    input {
        color: #E6EDF7 !important;
    }

    /* Buttons */
    .stButton > button {
        background-color: #2563EB;
        color: #FFFFFF !important;
        border: none;
        border-radius: 10px;
        padding: 0.7rem 1.5rem;
        font-weight: 650;
        width: 100%;
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        background-color: #1D4ED8;
        border: none;
        color: #FFFFFF !important;
    }

    /* Information banner */
    div[data-testid="stAlert"] {
        background-color: #172B49;
        border: 1px solid #294C7A;
        border-radius: 10px;
    }

    /* Horizontal divider */
    hr {
        border-color: #334155;
    }

</style>
""", unsafe_allow_html=True)


# ================================================
# 4. APPLICATION HEADER
# ================================================

st.title("✈️ Flight Fare Prediction")

st.write(
    "Estimate your flight fare using Machine Learning."
)

st.info(
    "Educational prediction demo based on historical "
    "2019 flight data. It does not provide live airline "
    "prices or booking quotes."
)


# ================================================
# 5. DATASET CATEGORIES
# ================================================

airlines = [
    "Air Asia",
    "Air India",
    "GoAir",
    "IndiGo",
    "Jet Airways",
    "Jet Airways Business",
    "Multiple carriers",
    "Multiple carriers Premium economy",
    "SpiceJet",
    "Trujet",
    "Vistara",
    "Vistara Premium economy"
]


sources = [
    "Banglore",
    "Chennai",
    "Delhi",
    "Kolkata",
    "Mumbai"
]


destinations = [
    "Banglore",
    "Cochin",
    "Delhi",
    "Hyderabad",
    "Kolkata",
    "New Delhi"
]


additional_info_options = [
    "1 Long layover",
    "1 Short layover",
    "2 Long layover",
    "Business class",
    "Change airports",
    "In-flight meal not included",
    "No info",
    "No check-in baggage included",
    "Red-eye flight"
]


stops_options = [
    "non-stop",
    "1 stop",
    "2 stops",
    "3 stops",
    "4 stops"
]


stops_map = {
    "non-stop": 0,
    "1 stop": 1,
    "2 stops": 2,
    "3 stops": 3,
    "4 stops": 4
}


# ================================================
# 6. FLIGHT INPUT FORM
# ================================================

st.subheader("✈ Flight Details")


# --------------------------------
# 01. Route Details
# --------------------------------

with st.container(border=True):

    st.markdown("### 01 · Route Details")

    airline = st.selectbox(
        "Airline",
        airlines
    )

    col1, col2 = st.columns(2)

    with col1:

        source = st.selectbox(
            "Source",
            sources
        )

    with col2:

        destination = st.selectbox(
            "Destination",
            destinations,
            index=1
        )


# --------------------------------
# 02. Journey Schedule
# --------------------------------

with st.container(border=True):

    st.markdown("### 02 · Journey Schedule")

    journey_date = st.date_input(
        "Journey Date",
        value=date(2019, 6, 1),
        min_value=date(2019, 3, 1),
        max_value=date(2019, 6, 27)
    )

    col1, col2 = st.columns(2)

    with col1:

        departure_time = st.time_input(
            "Departure Time",
            value=time(8, 0)
        )

    with col2:

        arrival_time = st.time_input(
            "Arrival Time",
            value=time(11, 0)
        )

    col1, col2 = st.columns(2)

    with col1:

        duration_hours = st.number_input(
            "Duration - Hours",
            min_value=0,
            max_value=50,
            value=3
        )

    with col2:

        duration_minutes = st.number_input(
            "Duration - Minutes",
            min_value=0,
            max_value=59,
            value=0
        )


# --------------------------------
# 03. Flight Information
# --------------------------------

with st.container(border=True):

    st.markdown("### 03 · Flight Information")

    stops = st.selectbox(
        "Total Stops",
        stops_options
    )

    additional_info = st.selectbox(
        "Additional Information",
        additional_info_options
    )


# ================================================
# 7. PREDICTION BUTTON
# ================================================

st.write("")

predict_button = st.button(
    "✈ Predict Flight Fare",
    type="primary"
)


# ================================================
# 8. VALIDATION AND PREDICTION
# ================================================

if predict_button:

    # --------------------------------
    # Source and destination validation
    # --------------------------------

    if source == destination:

        st.error(
            "Source and destination cannot be the same."
        )

    # --------------------------------
    # Duration validation
    # --------------------------------

    elif duration_hours == 0 and duration_minutes == 0:

        st.error(
            "Flight duration must be greater than zero."
        )

    else:

        # Convert departure time into minutes

        departure_minutes = (
            departure_time.hour * 60
            + departure_time.minute
        )

        # Convert arrival time into minutes

        arrival_minutes = (
            arrival_time.hour * 60
            + arrival_time.minute
        )

        # Calculate elapsed time
        # Supports overnight flights

        actual_duration = (
            arrival_minutes - departure_minutes
        ) % 1440

        # Convert entered duration into minutes

        entered_duration = (
            duration_hours * 60
            + duration_minutes
        )

        # Check duration difference

        if abs(actual_duration - entered_duration) >= 60:

            st.error(
                f"Invalid flight details! Based on your "
                f"departure and arrival times, the duration "
                f"should be approximately "
                f"{actual_duration // 60} hours and "
                f"{actual_duration % 60} minutes."
            )

        else:

            # ================================================
            # 9. FEATURE ENGINEERING
            # ================================================

            stops_encoded = stops_map[stops]

            input_data = pd.DataFrame([{

                "Journey_Day": journey_date.day,

                "Journey_Month": journey_date.month,

                "Journey_Weekday": (
                    journey_date.strftime("%A")
                ),

                "Dep_Hour": departure_time.hour,

                "Dep_Minute": departure_time.minute,

                "Arrival_Hour": arrival_time.hour,

                "Arrival_Minute": arrival_time.minute,

                "Duration_Minutes": entered_duration,

                "Stops_Encoded": stops_encoded,

                "Route_Legs": stops_encoded + 2,

                "Airline": airline,

                "Source": source,

                "Destination": destination,

                "Additional_Info": additional_info

            }])


            # ================================================
            # 10. ONE-HOT ENCODING
            # ================================================

            categorical_cols = [
                "Airline",
                "Source",
                "Destination",
                "Additional_Info",
                "Journey_Weekday"
            ]

            input_encoded = pd.get_dummies(
                input_data,
                columns=categorical_cols,
                drop_first=True
            )


            # ================================================
            # 11. ALIGN TRAINING COLUMNS
            # ================================================

            input_encoded = input_encoded.reindex(
                columns=feature_columns,
                fill_value=0
            )


            # ================================================
            # 12. MAKE PREDICTION
            # ================================================

            prediction = model.predict(
                input_encoded
            )[0]


            # ================================================
            # 13. DISPLAY PREDICTION RESULT
            # ================================================

            st.divider()

            st.markdown("## Your Fare Estimate")

            with st.container(border=True):

                st.markdown(
                    "### ✈ Prediction Successful"
                )

                st.caption(
                    f"{source} → {destination}  |  "
                    f"{airline}  |  {stops}"
                )

                st.divider()

                col1, col2 = st.columns([2, 1])

                with col1:

                    st.caption("ESTIMATED FLIGHT FARE")

                    st.markdown(
                        f"""
                        <h1 style="
                            color: #60A5FA;
                            font-size: 42px;
                            margin-top: 0;
                            margin-bottom: 0;
                        ">
                            ₹{prediction:,.0f}
                        </h1>
                        """,
                        unsafe_allow_html=True
                    )

                with col2:

                    st.caption("JOURNEY DATE")

                    st.markdown(
                        f"**{journey_date.strftime('%d %b %Y')}**"
                    )

                    st.caption("DURATION")

                    st.markdown(
                        f"**{duration_hours}h "
                        f"{duration_minutes}m**"
                    )

                st.divider()

                st.caption(
                    "This estimate is generated by a Random "
                    "Forest model trained on historical 2019 "
                    "flight data. It is not a live airline "
                    "price or booking quote."
                )

# ================================================
# FOOTER
# ================================================

st.divider()

footer_col1, footer_col2 = st.columns(2)

with footer_col1:
    st.caption("✈️ Flight Fare Prediction")

with footer_col2:
    st.caption(
        "Built with Python, Scikit-learn and Streamlit"
    )
