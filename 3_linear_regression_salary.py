# ===== 3. LINEAR REGRESSION on salary_data.csv =====
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression

# Block 2: Load
df = pd.read_csv("salary_data.csv")
print("Shape:", df.shape)

# Block 3: Clean
print("Missing:\n", df.isnull().sum())
print("Duplicates:", df.duplicated().sum())
df = df.drop_duplicates()
df = df.fillna(df.median())
print("After cleaning ->", df.shape)

# Block 4: Explore
print(df.head()); print(df.describe())
sns.scatterplot(x="YearsExperience", y="Salary", data=df); plt.title("Experience vs Salary"); plt.show()
print("Correlation:\n", df.corr())

# Block 5: X, y, split  (Block 6 scaling is optional for linear regression)
X = df[["YearsExperience"]].values
y = df["Salary"].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Block 7: Model  --- ONLY THIS CHANGES ---
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Block 8: Evaluate (regression metrics, not accuracy)
mse = mean_squared_error(y_test, y_pred)
print("Slope:", model.coef_[0], " Intercept:", model.intercept_)
print("MAE :", mean_absolute_error(y_test, y_pred))
print("MSE :", mse)
print("RMSE:", np.sqrt(mse))
r2 = r2_score(y_test, y_pred)
print("R2  :", r2)
print("Predicted salary for 10 years:", model.predict([[10]])[0])

# Block 9: Visualize
plt.scatter(X_train, y_train, alpha=0.4, label="Train")
plt.scatter(X_test, y_test, color="green", label="Test (actual)")
lx = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
plt.plot(lx, model.predict(lx), color="red", label="Regression line")
plt.xlabel("Years of experience"); plt.ylabel("Salary"); plt.legend(); plt.title("Linear Regression"); plt.show()
plt.scatter(y_pred, y_test - y_pred); plt.axhline(0, color="red")
plt.xlabel("Predicted"); plt.ylabel("Residual"); plt.title("Residual plot"); plt.show()

print(f"Conclusion: R2 = {r2:.2f}; years of experience explains most of the variation in salary.")
