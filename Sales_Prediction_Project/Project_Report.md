# Beginner-Friendly Project Report: Sales Prediction

## Introduction
In today's competitive business environment, predicting sales accurately is crucial for maximizing profits and optimizing advertising budgets. This project demonstrates a simple implementation of a Machine Learning solution to predict sales.

## Objective
To build a machine learning model that predicts product sales based on historical advertising budgets for TV, Radio, and Newspaper.

## Tools Used
- **Python**: Core programming language.
- **Pandas**: For data manipulation and analysis.
- **NumPy**: For numerical computations.
- **Matplotlib & Seaborn**: For data visualization.
- **Scikit-learn**: For machine learning algorithms and evaluation.
- **Jupyter Notebook**: For interactive data analysis.
- **Streamlit**: For building a simple web app interface.

## Dataset Description
The dataset contains records of advertising budgets and resulting sales.
- `TV`: TV advertising budget.
- `Radio`: Radio advertising budget.
- `Newspaper`: Newspaper advertising budget.
- `Sales`: Target variable, representing the product sales.

## Methodology
The project follows a standard Data Science workflow:
1. Data Loading and Cleaning
2. Exploratory Data Analysis (EDA)
3. Data Preparation (Train-Test Split)
4. Model Training
5. Model Evaluation
6. Deployment (Prediction script & Web App)

## Data Cleaning
- Checked for missing values and duplicates.
- The dataset used was clean, ensuring high-quality data for the models without the need for complex imputation.

## Exploratory Data Analysis (EDA)
- **Histograms**: Used to understand the distribution of each numerical feature.
- **Scatter Plots**: Showed relationships between individual advertising mediums (TV, Radio, Newspaper) and Sales. 
- **Correlation Heatmap**: Displayed statistical correlation, confirming that TV advertising often has the highest correlation with Sales.

## Model Building
Three algorithms were trained and compared:
1. **Linear Regression**: A simple model that assumes a straight-line relationship between inputs and output.
2. **Decision Tree Regressor**: A tree-based model that splits data based on feature conditions to make predictions.
3. **Random Forest Regressor**: An ensemble method combining multiple decision trees to improve accuracy and prevent overfitting.

## Evaluation
The models were evaluated using standard regression metrics:
- **MAE (Mean Absolute Error)**: Average absolute difference between actual and predicted values.
- **RMSE (Root Mean Squared Error)**: Penalizes larger errors more than MAE.
- **R² Score**: Indicates how well the model explains the variance in the data (closer to 1.0 is better).

## Result
The models performed well, with Random Forest Regressor typically achieving the highest R² score and lowest errors. The best-performing model was saved as `model.pkl` and integrated into the prediction scripts.

## Conclusion
We successfully built a machine learning pipeline that predicts sales based on advertising spend. The project demonstrates the importance of data analysis and how different algorithms perform on the same dataset.

## Future Scope
- Collecting more data features (e.g., online ad spend, social media reach).
- Testing more complex models to further improve accuracy.
- Deploying the application online for real-time predictions by business users.
