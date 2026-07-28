# Sales-prediction-ml-2.0-
# Sales Prediction Using Machine Learning


## Project Overview
This project builds a simple machine learning model to predict product sales based on advertising budgets for TV, Radio, and Newspaper. It is designed as a beginner-level data science project.

## Dataset
The dataset contains information about advertising budgets and corresponding sales.
Columns:
- **TV**: Budget for TV advertising
- **Radio**: Budget for Radio advertising
- **Newspaper**: Budget for Newspaper advertising
- **Sales**: Product sales (Target Variable)

## Installation
1. Install Python 3.7+
2. Clone or download this project folder.
3. Install required libraries using the following command:
   ```bash
   pip install -r requirements.txt
   ```

## How to Run
1. **Train the Model**: Run this script to train the model and save it as `model.pkl`.
   ```bash
   python train_model.py
   ```
2. **Make a Prediction (Terminal)**: Run this script to predict sales from the command line.
   ```bash
   python predict.py
   ```
3. **Run the Web App**: Run this command to start the Streamlit web app.
   ```bash
   streamlit run app.py
   ```
4. **View the Notebook**: Run `jupyter notebook` and open `notebook/Sales_Prediction.ipynb` to see the complete data analysis and model training steps.

## Project Structure
- `dataset/sales.csv`: The dataset used for training.
- `notebook/Sales_Prediction.ipynb`: Jupyter notebook containing Data Analysis and Modeling.
- `app.py`: Streamlit web app for predictions.
- `train_model.py`: Python script to train and save the machine learning model.
- `predict.py`: Python script to make predictions from the terminal.
- `requirements.txt`: List of dependencies required to run the project.
- `README.md`: This file.
- `Project_Report.md`: Detailed documentation report.
- `model.pkl`: The saved machine learning model (generated after running `train_model.py`).

## Algorithms Used
1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

## Results
The **Random Forest Regressor** typically provides the best accuracy based on the R² score, minimizing the error between predicted and actual sales.

## Future Improvements
- Test more advanced algorithms like XGBoost.
- Add more features if available (e.g., season, holiday effects).
- Deploy the Streamlit app to a cloud platform.
