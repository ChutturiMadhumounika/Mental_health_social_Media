import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error

# -------------------------------
# 1. Load and preprocess dataset
# -------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(r"C:\Users\chitt\OneDrive\Desktop\AICW DataSet\mental_health_social_media_dataset.csv")
    df = df.drop_duplicates()

    # Convert relevant columns to numeric
    for col in ['social_media_time_min', 'daily_screen_time_min',
                'negative_interactions_count', 'stress_level']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Drop rows with missing values
    df = df.dropna(subset=['social_media_time_min', 'daily_screen_time_min',
                           'negative_interactions_count', 'stress_level'])
    return df

df = load_data()

# -------------------------------
# 2. Train polynomial regression
# -------------------------------
X = df[['social_media_time_min', 'daily_screen_time_min', 'negative_interactions_count']]
y = df['stress_level']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build pipeline (Polynomial + Linear Regression)
poly_model = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("linear", LinearRegression())
])

poly_model.fit(X_train, y_train)

y_pred = poly_model.predict(X_test)

# -------------------------------
# 3. Streamlit UI
# -------------------------------
st.title("📊 Stress Level Prediction App")

# Show model accuracy
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
st.write(f"**Model Accuracy:** R² = {r2:.3f}, RMSE = {rmse:.3f}")

# User inputs for all features
social_media_time_min = st.number_input("Social media time (minutes):", min_value=0, step=10)
daily_screen_time_min = st.number_input("Daily screen time (minutes):", min_value=0, step=10)
negative_interactions_count = st.number_input("Negative interactions count:", min_value=0, step=1)

if st.button("Predict"):
    input_data = pd.DataFrame({
        'social_media_time_min': [social_media_time_min],
        'daily_screen_time_min': [daily_screen_time_min],
        'negative_interactions_count': [negative_interactions_count]
    })
    prediction = poly_model.predict(input_data)
    st.success(f"Predicted stress_level: {prediction[0]:.2f}")