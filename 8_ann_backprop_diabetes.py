# ===== 8. ANN BACKPROPAGATION (numpy from scratch) on diabetes.csv =====
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Block 2: Load
df = pd.read_csv("diabetes.csv")
print("Shape:", df.shape)

# Block 3: Clean (zeros are impossible in these columns -> treat as missing -> median)
cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
print("Zeros before:\n", (df[cols] == 0).sum())
df[cols] = df[cols].replace(0, np.nan)
df[cols] = df[cols].fillna(df[cols].median())
df = df.drop_duplicates()
print("Missing left:", df.isnull().sum().sum())

# Block 4: Explore
print(df.head()); print(df.describe())
sns.countplot(x="Outcome", data=df); plt.show()
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm"); plt.show()

# Block 5/6: split + scale
X = df.drop("Outcome", axis=1).values
y = df["Outcome"].values.reshape(-1, 1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Block 7: Model = neural network trained with backpropagation
def sigmoid(z): return 1 / (1 + np.exp(-z))
def sigmoid_derivative(a): return a * (1 - a)

def train(X, Y, hidden=8, lr=0.5, epochs=3000, seed=42):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 0.5, (X.shape[1], hidden)); b1 = np.zeros((1, hidden))
    W2 = rng.normal(0, 0.5, (hidden, Y.shape[1])); b2 = np.zeros((1, Y.shape[1]))
    losses = []
    for _ in range(epochs):
        A1 = sigmoid(X @ W1 + b1)                         # forward pass
        A2 = sigmoid(A1 @ W2 + b2)
        error = Y - A2
        losses.append(np.mean(error ** 2))
        d2 = error * sigmoid_derivative(A2)               # backward pass
        d1 = (d2 @ W2.T) * sigmoid_derivative(A1)
        W2 += lr * A1.T @ d2 / len(X); b2 += lr * d2.mean(axis=0, keepdims=True)    # weight update
        W1 += lr * X.T @ d1 / len(X);  b1 += lr * d1.mean(axis=0, keepdims=True)
    return (W1, b1, W2, b2), losses

def predict(p, X):
    W1, b1, W2, b2 = p
    return sigmoid(sigmoid(X @ W1 + b1) @ W2 + b2)

params, losses = train(X_train, y_train)
y_pred = (predict(params, X_test) > 0.5).astype(int)

# Block 8: Evaluate
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)
print(classification_report(y_test, y_pred))

# Extra test: XOR
Xx = np.array([[0,0],[0,1],[1,0],[1,1]], float); Yx = np.array([[0],[1],[1],[0]], float)
p_xor, _ = train(Xx, Yx, hidden=4, lr=2.0, epochs=10000)
print("XOR outputs:", np.round(predict(p_xor, Xx).ravel(), 3))

# Block 9: Visualize
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(losses); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("MSE loss"); ax[0].set_title("Loss curve")
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues", ax=ax[1]); ax[1].set_title("Confusion Matrix")
plt.show()

print(f"Conclusion: Backprop ANN achieved {acc:.2%} accuracy on diabetes data and solved XOR.")
# Library alternative: MLPClassifier(hidden_layer_sizes=(8,), max_iter=1000); plt.plot(model.loss_curve_)
