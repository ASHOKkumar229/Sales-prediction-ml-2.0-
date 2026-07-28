# Import required libraries
import pickle
import numpy as np

# Define the path to the model
MODEL_PATH = "model.pkl"

def main():
    print("--- Sales Prediction Script ---")
    
    # Get user input for advertising budget
    try:
        tv = float(input("Enter TV Advertising Budget ($): "))
        radio = float(input("Enter Radio Advertising Budget ($): "))
        newspaper = float(input("Enter Newspaper Advertising Budget ($): "))
    except ValueError:
        print("Invalid input! Please enter numerical values.")
        return
        
    # Prepare data for prediction
    # Data needs to be in a 2D array format: [[TV, Radio, Newspaper]]
    input_data = np.array([[tv, radio, newspaper]])
    
    # Load the saved model
    try:
        with open(MODEL_PATH, 'rb') as file:
            model = pickle.load(file)
    except FileNotFoundError:
        print(f"Error: {MODEL_PATH} not found. Please run train_model.py first.")
        return
        
    # Predict Sales
    prediction = model.predict(input_data)
    
    # Print the predicted sales
    print(f"\n=> Predicted Sales: {prediction[0]:.2f} Units")

if __name__ == "__main__":
    main()
