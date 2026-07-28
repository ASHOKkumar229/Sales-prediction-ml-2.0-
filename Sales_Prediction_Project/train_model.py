# Import required libraries
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os

# Define the path to the dataset and model
DATASET_PATH = "dataset/sales.csv"
MODEL_PATH = "model.pkl"

def main():
    # Load CSV file
    print("Loading dataset...")
    if not os.path.exists(DATASET_PATH):
        print(f"Error: {DATASET_PATH} not found. Please run the script from the root of the project or ensure the dataset exists.")
        return
        
    df = pd.read_csv(DATASET_PATH)
    
    # Split features and target
    # X contains TV, Radio, and Newspaper
    # y contains Sales (the value we want to predict)
    X = df[['TV', 'Radio', 'Newspaper']]
    y = df['Sales']
    
    # Train-Test Split (80% for training, 20% for testing)
    print("Splitting data into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train Linear Regression model
    print("Training Linear Regression model...")
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    # Predict test data
    lr_pred = lr_model.predict(X_test)
    
    # Train Decision Tree model
    print("Training Decision Tree Regressor...")
    dt_model = DecisionTreeRegressor(random_state=42)
    dt_model.fit(X_train, y_train)
    # Predict test data
    dt_pred = dt_model.predict(X_test)
    
    # Train Random Forest model
    print("Training Random Forest Regressor...")
    rf_model = RandomForestRegressor(random_state=42)
    rf_model.fit(X_train, y_train)
    # Predict test data
    rf_pred = rf_model.predict(X_test)
    
    # Evaluate models function
    def evaluate(model_name, y_true, y_pred):
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        return mae, rmse, r2
        
    lr_metrics = evaluate("Linear Regression", y_test, lr_pred)
    dt_metrics = evaluate("Decision Tree", y_test, dt_pred)
    rf_metrics = evaluate("Random Forest", y_test, rf_pred)
    
    # Compare all models in a simple table
    print("\nModel Comparison:")
    print("-" * 50)
    print(f"{'Model':<20} | {'MAE':<8} | {'RMSE':<8} | {'R² Score':<8}")
    print("-" * 50)
    print(f"{'Linear Regression':<20} | {lr_metrics[0]:.4f} | {lr_metrics[1]:.4f} | {lr_metrics[2]:.4f}")
    print(f"{'Decision Tree':<20} | {dt_metrics[0]:.4f} | {dt_metrics[1]:.4f} | {dt_metrics[2]:.4f}")
    print(f"{'Random Forest':<20} | {rf_metrics[0]:.4f} | {rf_metrics[1]:.4f} | {rf_metrics[2]:.4f}")
    print("-" * 50)
    
    # Select the best model 
    best_model = rf_model
    best_model_name = "Random Forest Regressor"
    
    # Save the best model using pickle
    print(f"\nSaving {best_model_name} as {MODEL_PATH}...")
    with open(MODEL_PATH, 'wb') as file:
        pickle.dump(best_model, file)
        
    print("Model saved successfully. You can now use predict.py or app.py")

if __name__ == "__main__":
    main()
