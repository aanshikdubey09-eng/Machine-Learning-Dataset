# ===== 4. LOGISTIC REGRESSION on breast_cancer.csv =====
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, roc_auc_score
from sklearn.linear_model import LogisticRegression

# Block 2: Load
df = pd.read_csv("breast_cancer.csv")
print("Shape:", df.shape)

# Block 3: Clean
print("Missing:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("Duplicates:", df.duplicated().sum())
df = df.drop_duplicates()
df = df.drop("id", axis=1)
df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})     # encode target
df = df.fillna(df.median(numeric_only=True))
print("After cleaning ->", df.shape)

# Block 4: Explore
print(df.head()); print(df.describe().T.head(10))
sns.countplot(x="diagnosis", data=df); plt.title("0 = Benign, 1 = Malignant"); plt.show()
plt.figure(figsize=(8, 6)); sns.heatmap(df.iloc[:, :11].corr(), cmap="coolwarm"); plt.show()

# Block 5: X, y, split
X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Block 6: Scale
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Block 7: Model  --- ONLY THIS CHANGES ---
model = LogisticRegression(max_iter=1000)
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)

# Block 8: Evaluate
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)
print(classification_report(y_test, y_pred, target_names=["Benign", "Malignant"]))

# Block 9: Visualize
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues", ax=ax[0])
ax[0].set_title("Confusion Matrix"); ax[0].set_xlabel("Predicted"); ax[0].set_ylabel("Actual")
proba = model.predict_proba(X_test_s)[:, 1]
fpr, tpr, _ = roc_curve(y_test, proba)
ax[1].plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, proba):.3f}"); ax[1].plot([0, 1], [0, 1], "--")
ax[1].set_title("ROC Curve"); ax[1].legend()
coef = pd.Series(model.coef_[0], index=X.columns).sort_values()
pd.concat([coef.head(5), coef.tail(5)]).plot.barh(ax=ax[2]); ax[2].set_title("Top coefficients")
plt.tight_layout(); plt.show()

print(f"Conclusion: Logistic regression achieved {acc:.2%} accuracy in detecting malignant tumours.")
