This project predicts the likelihood of heart disease using clinical data. 
The main focus is to maximize **Recall** to minimize missed diagnoses.

### Key Results:
- **Best Model:** XGBoost
- **Optimized Recall:** %98.0 (at 0.35 threshold)
- **Techniques Used:** Pipeline Architecture, Robust Scaling, Threshold Tuning.

### How to Run:
1. Install requirements: `pip install -r requirements.txt`
2. Run the experiment: `python main.py`

## Project Visuals

### 1. Correlation Matrix
![Correlation](images/Correlation_Matrix.png)

### 2. Model Performance Comparison
![Comparison](images/Model_Performance.png)

### 3. Feature Importance
![Importance](images/Feature_Importance.png)

### 4. Confusion Matrices (Threshold: 0.35)
![Confusion Matrix](images/Confusion_Matrices.png)

### 5. Heart Rate Distribution
![Violin Plot](images/MaxHR_Distribution.png)