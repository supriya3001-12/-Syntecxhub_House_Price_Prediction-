import pandas as pd


data = pd.read_csv("Housing.csv")


print(data.head())
print(data.isnull().sum())


numeric_cols = data.select_dtypes(include=['number']).columns
categorical_cols = data.select_dtypes(include=['object', 'string']).columns


data[numeric_cols] = data[numeric_cols].fillna(data[numeric_cols].mean())


for col in categorical_cols:
    data[col] = data[col].fillna(data[col].mode()[0])


print(data.isnull().sum())

data = pd.get_dummies(data, drop_first=True)

print(data.head())
X = data.drop("price", axis=1)   
y = data["price"]                
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

y_pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("Root Mean Squared Error (RMSE):", rmse)
print("R² Score:", r2)
from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X, y, cv=5, scoring='r2')
print("Cross-validated R² scores:", scores)
print("Average R²:", scores.mean())
coeff_df = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
print(coeff_df)
import joblib
joblib.dump(model, "house_price_model.pkl")
example = X_test.iloc[0:5]
predictions = model.predict(example)
print("Predicted:", predictions)
print("Actual:", y_test.iloc[0:5].values)