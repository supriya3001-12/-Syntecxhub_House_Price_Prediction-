
# Syntecxhub House Price Prediction

## 📌 Objective
Predict house prices using structured housing data with features like area, bedrooms, bathrooms, and amenities.

## ⚙️ Workflow
- Loaded and cleaned dataset using pandas
- Converted categorical variables to dummy indicators
- Selected features and split into training/testing sets
- Trained a Linear Regression model using scikit-learn
- Evaluated performance using RMSE and R²
- Interpreted feature coefficients
- Saved the trained model using joblib
- Demonstrated predictions on test samples vs actual prices

## 📊 Results
- RMSE: ~1.32M  
- R² Score: ~0.65  
- Cross-validation average R²: ~0.64  

## 📈 Example Predictions
Predicted: [5164653, 722427, 3109863, 4612075, 3294646]
Actual:    [4600000, 665000, 3710000, 6440000, 2800000]


## 🚀 Tech Stack
- Python
- pandas
- scikit-learn
- numpy
- joblib
- matplotlib (optional for visualization)

  ## 📂 How to Run
```bash
pip install -r requirements.txt
python house_price_prediction.py
