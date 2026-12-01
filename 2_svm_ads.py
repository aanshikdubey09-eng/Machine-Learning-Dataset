# ===== 2. SVM on social_network_ads.csv (Age, Salary -> Purchased) =====
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.svm import SVC

# Block 2: Load
df = pd.read_csv("social_network_ads.csv")
print("Shape:", df.shape)

# Block 3: Clean
print("Missing:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("Duplicates:", df.duplicated().sum())
df = df.drop_duplicates()
df = df.drop("UserID", axis=1)                          # ID is not a feature
df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1})   # encode text
df = df.fillna(df.median(numeric_only=True))
print("After cleaning ->", df.shape)

# Block 4: Explore
print(df.head()); print(df.describe())
sns.countplot(x="Purchased", data=df); plt.show()
sns.heatmap(df.corr(), annot=True, cmap="coolwarm"); plt.show()

# Block 5: X, y, split (only 2 features so the boundary can be drawn)
X = df[["Age", "EstimatedSalary"]].values
y = df["Purchased"].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

# Block 6: Scale
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Block 7: Model  --- ONLY THIS CHANGES ---
model = SVC(kernel="rbf", gamma="scale")
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)

# Block 8: Evaluate
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)
print(classification_report(y_test, y_pred))

# Block 9: Visualize
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
plt.title("SVM Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.show()

xx, yy = np.meshgrid(np.linspace(X[:, 0].min()-2, X[:, 0].max()+2, 300),
                     np.linspace(X[:, 1].min()-10000, X[:, 1].max()+10000, 300))
Z = model.predict(scaler.transform(np.c_[xx.ravel(), yy.ravel()])).reshape(xx.shape)
plt.figure()
plt.contourf(xx, yy, Z, alpha=0.3)
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, edgecolor="k", s=25)
plt.xlabel("Age"); plt.ylabel("Estimated salary"); plt.title("SVM (RBF) Decision Boundary"); plt.show()

print(f"Conclusion: SVM achieved {acc:.2%} accuracy in predicting purchases from age and salary.")
