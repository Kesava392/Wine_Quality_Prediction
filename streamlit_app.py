import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# -----------------------------
# Page Configuration
# -----------------------------

st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="centered"
)


# -----------------------------
# Load Dataset
# -----------------------------

df = pd.read_csv("winequality-red.csv", sep=";")


# -----------------------------
# Separate Input and Output
# -----------------------------

X = df.drop("quality", axis=1)
y = df["quality"]


# -----------------------------
# Split Dataset
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# -----------------------------
# Feature Scaling
# -----------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# -----------------------------
# Train Model
# -----------------------------

model = LogisticRegression(max_iter=2000)

model.fit(X_train_scaled, y_train)


# -----------------------------
# Streamlit GUI
# -----------------------------

st.title("🍷 Wine Quality Prediction")

st.write(
    "Enter the wine characteristics below to predict its quality."
)


# -----------------------------
# Input Fields
# -----------------------------

fixed_acidity = st.number_input(
    "Fixed Acidity",
    value=7.4
)

volatile_acidity = st.number_input(
    "Volatile Acidity",
    value=0.70
)

citric_acid = st.number_input(
    "Citric Acid",
    value=0.00
)

residual_sugar = st.number_input(
    "Residual Sugar",
    value=1.9
)

chlorides = st.number_input(
    "Chlorides",
    value=0.076
)

free_sulfur_dioxide = st.number_input(
    "Free Sulfur Dioxide",
    value=11.0
)

total_sulfur_dioxide = st.number_input(
    "Total Sulfur Dioxide",
    value=34.0
)

density = st.number_input(
    "Density",
    value=0.9978
)

pH = st.number_input(
    "pH",
    value=3.51
)

sulphates = st.number_input(
    "Sulphates",
    value=0.56
)

alcohol = st.number_input(
    "Alcohol",
    value=9.4
)


# -----------------------------
# Prediction
# -----------------------------

if st.button("🔮 Predict Quality"):

    new_wine = pd.DataFrame(
        [[
            fixed_acidity,
            volatile_acidity,
            citric_acid,
            residual_sugar,
            chlorides,
            free_sulfur_dioxide,
            total_sulfur_dioxide,
            density,
            pH,
            sulphates,
            alcohol
        ]],
        columns=X.columns
    )

    # Scale user input
    new_wine_scaled = scaler.transform(new_wine)

    # Make prediction
    prediction = model.predict(new_wine_scaled)[0]

    # Display result
    st.success(
        f"🍷 Predicted Wine Quality: {prediction}"
    )


# -----------------------------
# Dataset Information
# -----------------------------

st.subheader("Dataset Information")

st.write(
    f"Number of samples: {len(df)}"
)

st.write(
    f"Number of features: {len(X.columns)}"
)