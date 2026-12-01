# ===== 7. K-MEANS on mall_customers.csv =====
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Block 2: Load
df = pd.read_csv("mall_customers.csv")
print("Shape:", df.shape)

# Block 3: Clean
print("Missing:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("Duplicates:", df.duplicated().sum())
df = df.drop_duplicates()
df = df.drop("CustomerID", axis=1)
df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1})
df = df.fillna(df.median(numeric_only=True))

# Block 4: Explore
print(df.head()); print(df.describe())
sns.pairplot(df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]); plt.show()

# Block 5/6: features, NO train/test split, scale
X = df[["Annual Income (k$)", "Spending Score (1-100)"]].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow method to choose k
inertias = [KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled).inertia_ for k in range(1, 11)]

# Block 7: Model  --- ONLY THIS CHANGES --- (no y used)
model = KMeans(n_clusters=5, random_state=42, n_init=10)
labels = model.fit_predict(X_scaled)

# Block 8: Evaluate (no accuracy for clustering)
print("Inertia:", model.inertia_)
print("Silhouette score:", silhouette_score(X_scaled, labels))
print(df.assign(Cluster=labels).groupby("Cluster").mean().round(1))

# Block 9: Visualize
centers = scaler.inverse_transform(model.cluster_centers_)
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].plot(range(1, 11), inertias, marker="o"); ax[0].set_title("Elbow method"); ax[0].set_xlabel("k"); ax[0].set_ylabel("Inertia")
ax[1].scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis")
ax[1].scatter(centers[:, 0], centers[:, 1], c="red", marker="X", s=200, label="Centroids")
ax[1].set_xlabel("Annual income (k$)"); ax[1].set_ylabel("Spending score"); ax[1].set_title("Customer clusters"); ax[1].legend()
plt.show()

print("Conclusion: K-Means found 5 customer segments based on income and spending.")
