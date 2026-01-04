
import streamlit as st
import joblib
import numpy as np

# Load trained model
model = joblib.load("logistic_regression_iris.pkl")

# Class labels
class_names = ["Setosa", "Versicolor", "Virginica"]

# Page config
st.set_page_config(page_title="Iris Prediction App", page_icon="🌸", layout="centered")

# App title
st.title("🌸 Iris Flower Prediction")
st.markdown("Adjust the sliders below to predict the **Iris species**")

st.divider()

# Layout: two columns
col1, col2 = st.columns(2)

with col1:
    sepal_length = st.slider("🌿 Sepal Length (cm)", 4.0, 8.0, 5.1, 0.1)
    sepal_width  = st.slider("🌿 Sepal Width (cm)", 2.0, 4.5, 3.5, 0.1)

with col2:
    petal_length = st.slider("🌸 Petal Length (cm)", 1.0, 7.0, 1.4, 0.1)
    petal_width  = st.slider("🌸 Petal Width (cm)", 0.1, 2.5, 0.2, 0.1)

st.divider()

# Predict button (centered)
if st.button("🔮 Predict Iris Species", use_container_width=True):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(input_data)[0]
    
    st.success(f"🌼 **Predicted Class:** {class_names[prediction]}")
