# ===== 6. NAIVE BAYES on students.csv =====
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.naive_bayes import GaussianNB

# Block 2: Load
df = pd.read_csv("students.csv")
print("Shape:", df.shape)

# Block 3: Clean
print("Missing:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("Duplicates:", df.duplicated().sum())
df = df.drop_duplicates()
df = df.fillna(df.median(numeric_only=True))
df["Result"] = df["Result"].map({"Fail": 0, "Pass": 1})
print("After cleaning ->", df.shape)

# Block 4: Explore
print(df.head()); print(df.describe())
sns.countplot(x="Result", data=df); plt.show()
sns.pairplot(df, hue="Result"); plt.show()

# Block 5: X, y  (Block 6: NO scaling needed for Naive Bayes)
X = df.drop("Result", axis=1)
y = df["Result"]

# Block 7/8: Model + accuracy on several test splits
for ts in [0.2, 0.3, 0.4]:
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=ts, random_state=42, stratify=y)
    m = GaussianNB().fit(Xtr, ytr)
    print(f"Test size {ts}: accuracy = {accuracy_score(yte, m.predict(Xte)):.4f}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
# --- ONLY THIS CHANGES ---
model = GaussianNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print("\nAccuracy (30% test):", acc)
print(classification_report(y_test, y_pred, target_names=["Fail", "Pass"]))
new = pd.DataFrame([[6, 80, 70]], columns=X.columns)
print("New student [6h, 80% attendance, 70 prev] ->", "Pass" if model.predict(new)[0] == 1 else "Fail")

# Block 9: Visualize
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
plt.title("Naive Bayes Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.show()

print(f"Conclusion: Naive Bayes achieved {acc:.2%} accuracy on the test data.")
