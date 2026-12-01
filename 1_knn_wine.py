# ===== 1. kNN on wine.csv =====
# Block 1: Imports
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.neighbors import KNeighborsClassifier

# Block 2: Load data
df = pd.read_csv("wine.csv")
print("Shape:", df.shape)

# Block 3: Clean data
print("Missing values:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()
df = df.fillna(df.median(numeric_only=True))          # fill missing with median
print("After cleaning ->", df.shape, "| missing left:", df.isnull().sum().sum())

# Block 4: Explore
print(df.head()); print(df.describe())
sns.countplot(x="class", data=df); plt.title("Class distribution"); plt.show()
plt.figure(figsize=(10, 8)); sns.heatmap(df.corr(), cmap="coolwarm"); plt.title("Correlation"); plt.show()

# Block 5: X, y and split
X = df.drop("class", axis=1).values
y = df["class"].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Block 6: Scale (kNN is distance based, so scaling is a must)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Block 7: Model  --- ONLY THIS CHANGES ---
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Block 8: Evaluate (print correct and wrong predictions)
for i in range(len(y_test)):
    status = "CORRECT" if y_test[i] == y_pred[i] else "WRONG"
    print(f"{status}: actual={y_test[i]}, predicted={y_pred[i]}")
print("\nCorrect:", np.sum(y_test == y_pred), " Wrong:", np.sum(y_test != y_pred))
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)
print(classification_report(y_test, y_pred))

# Block 9: Visualize
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
plt.title("kNN Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.show()
ks = range(1, 21)
scores = [KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train).score(X_test, y_test) for k in ks]
plt.plot(ks, scores, marker="o"); plt.xlabel("k"); plt.ylabel("Accuracy"); plt.title("Accuracy vs k"); plt.show()

print(f"Conclusion: kNN (k=3) achieved {acc:.2%} accuracy on the wine data.")
