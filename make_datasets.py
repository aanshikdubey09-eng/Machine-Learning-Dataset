# Creates the CSV files used by the 8 programs. Run once:  python make_datasets.py
# Some missing values, duplicates and fake zeros are deliberately left in so the cleaning step has work to do.
import numpy as np, pandas as pd
from sklearn.datasets import load_wine, load_breast_cancer, make_blobs
rng = np.random.default_rng(42)

def mess(df, cols, n_nan=6, n_dup=3):
    df = df.copy()
    for c in cols:
        df.loc[rng.choice(df.index, n_nan, replace=False), c] = np.nan
    return pd.concat([df, df.sample(n_dup, random_state=1)], ignore_index=True)

# 1. wine.csv
w = load_wine(as_frame=True).frame.rename(columns={"target": "class"})
mess(w, ["alcohol", "malic_acid", "proline"]).to_csv("wine.csv", index=False)

# 2. social_network_ads.csv  (Age, Salary -> Purchased)
n = 400
age = rng.integers(18, 60, n); sal = rng.integers(15000, 150000, n)
p = 1 / (1 + np.exp(-((age - 40) * 0.25 + (sal - 80000) / 12000)))
ads = pd.DataFrame({"UserID": 15600000 + np.arange(n), "Gender": rng.choice(["Male", "Female"], n),
                    "Age": age, "EstimatedSalary": sal, "Purchased": (rng.random(n) < p).astype(int)})
mess(ads, ["Age", "EstimatedSalary"], 5, 2).to_csv("social_network_ads.csv", index=False)

# 3. salary_data.csv
exp = rng.uniform(1, 15, 60).round(1)
sd = pd.DataFrame({"YearsExperience": exp, "Salary": (30000 + 7000 * exp + rng.normal(0, 6000, 60)).round(0)})
mess(sd, ["Salary", "YearsExperience"], 3, 2).to_csv("salary_data.csv", index=False)

# 4. breast_cancer.csv
bc = load_breast_cancer(as_frame=True)
b = bc.data.copy(); b.insert(0, "id", np.arange(842000, 842000 + len(b)))
b["diagnosis"] = np.where(bc.target == 0, "M", "B")
mess(b, ["mean radius", "mean texture"], 5, 2).to_csv("breast_cancer.csv", index=False)

# 5. playtennis.csv
pt = [["Sunny","Hot","High","Weak","No"],["Sunny","Hot","High","Strong","No"],["Overcast","Hot","High","Weak","Yes"],
 ["Rain","Mild","High","Weak","Yes"],["Rain","Cool","Normal","Weak","Yes"],["Rain","Cool","Normal","Strong","No"],
 ["Overcast","Cool","Normal","Strong","Yes"],["Sunny","Mild","High","Weak","No"],["Sunny","Cool","Normal","Weak","Yes"],
 ["Rain","Mild","Normal","Weak","Yes"],["Sunny","Mild","Normal","Strong","Yes"],["Overcast","Mild","High","Strong","Yes"],
 ["Overcast","Hot","Normal","Weak","Yes"],["Rain","Mild","High","Strong","No"]]
d = pd.DataFrame(pt, columns=["Outlook", "Temperature", "Humidity", "Wind", "PlayTennis"])
d.insert(0, "Day", [f"D{i}" for i in range(1, 15)]); d.to_csv("playtennis.csv", index=False)

# 6. students.csv
n = 250
h = rng.uniform(0, 10, n); a = rng.uniform(40, 100, n); pv = rng.uniform(30, 100, n)
sc = 4 * h + 0.3 * a + 0.3 * pv + rng.normal(0, 6, n)
st = pd.DataFrame({"HoursStudied": h.round(1), "Attendance": a.round(1), "PrevScore": pv.round(1),
                   "Result": np.where(sc > 55, "Pass", "Fail")})
mess(st, ["HoursStudied", "Attendance", "PrevScore"], 5, 3).to_csv("students.csv", index=False)

# 7. mall_customers.csv
pts, _ = make_blobs(n_samples=200, centers=5, cluster_std=1.0, random_state=42)
inc = 15 + (pts[:, 0] - pts[:, 0].min()) / np.ptp(pts[:, 0]) * 120
spd = 1 + (pts[:, 1] - pts[:, 1].min()) / np.ptp(pts[:, 1]) * 98
mc = pd.DataFrame({"CustomerID": np.arange(1, 201), "Gender": rng.choice(["Male", "Female"], 200),
                   "Age": rng.integers(18, 70, 200), "Annual Income (k$)": inc.round(0), "Spending Score (1-100)": spd.round(0)})
mess(mc, ["Age"], 4, 0).to_csv("mall_customers.csv", index=False)

# 8. diabetes.csv (Pima-style, with fake zeros like the real file)
n = 600
dg = pd.DataFrame({"Pregnancies": rng.poisson(3.5, n), "Glucose": rng.normal(120, 30, n).clip(60, 200).round(),
    "BloodPressure": rng.normal(70, 12, n).clip(40, 110).round(), "SkinThickness": rng.normal(28, 8, n).clip(8, 60).round(),
    "Insulin": rng.normal(110, 60, n).clip(15, 400).round(), "BMI": rng.normal(32, 6, n).clip(18, 55).round(1),
    "DiabetesPedigreeFunction": rng.gamma(2, 0.25, n).round(3), "Age": rng.integers(21, 70, n)})
z = (dg.Glucose - 120) / 20 + (dg.BMI - 32) / 8 + dg.Age / 40 - 1.2 + rng.normal(0, 0.8, n)
dg["Outcome"] = (z > 0).astype(int)
for c, k in [("Glucose", 5), ("BloodPressure", 30), ("SkinThickness", 120), ("Insulin", 220), ("BMI", 10)]:
    dg.loc[rng.choice(n, k, replace=False), c] = 0
dg.to_csv("diabetes.csv", index=False)
print("CSV files created.")
