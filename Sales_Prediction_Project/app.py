# Import required libraries
import streamlit as st
import pickle
import numpy as np

# Define the path to the model
MODEL_PATH = "model.pkl"

# Load the saved model
try:
    with open(MODEL_PATH, 'rb') as file:
        model = pickle.load(file)
except FileNotFoundError:
    model = None

# Create the simple UI interface
st.title("📈 Sales Prediction App")
st.write("Enter the advertising budget for TV, Radio, and Newspaper to predict sales.")

# Create input boxes for the user
tv = st.number_input("TV Advertising Budget ($)", min_value=0.0, max_value=1000.0, value=100.0, step=10.0)
radio = st.number_input("Radio Advertising Budget ($)", min_value=0.0, max_value=1000.0, value=50.0, step=10.0)
newspaper = st.number_input("Newspaper Advertising Budget ($)", min_value=0.0, max_value=1000.0, value=25.0, step=10.0)

# Create a Predict button
if st.button("Predict Sales"):
    if model is not None:
        # Prepare input data as a 2D array
        input_data = np.array([[tv, radio, newspaper]])
        
        # Predict the sales
        prediction = model.predict(input_data)
        
        # Display predicted sales
        st.success(f"Predicted Sales: **{prediction[0]:.2f} Units**")
    else:
        # Show error if model is not found
        st.error("Model not found! Please run train_model.py first to generate model.pkl.")
