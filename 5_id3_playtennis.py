# ===== 5. ID3 DECISION TREE on playtennis.csv (from scratch) =====
import math
import pandas as pd
import matplotlib.pyplot as plt

# Block 2: Load
df = pd.read_csv("playtennis.csv")
print(df)

# Block 3: Clean
df = df.drop("Day", axis=1)                              # ID column, not a feature
df = df.apply(lambda c: c.str.strip() if c.dtype == "object" else c)   # remove stray spaces
print("Missing:", df.isnull().sum().sum(), "| Duplicates:", df.duplicated().sum())
df = df.fillna(df.mode().iloc[0])                        # categorical -> fill with mode
target = "PlayTennis"

# Block 4/5: ID3 needs no split or scaling. Core functions:
def entropy(series):
    p = series.value_counts(normalize=True)
    return -sum(p * p.apply(math.log2))

def info_gain(data, attr):
    total = entropy(data[target])
    rem = sum(len(s) / len(data) * entropy(s[target]) for _, s in data.groupby(attr))
    return total - rem

# Block 7: Model (recursive tree builder)
def id3(data, attrs):
    if data[target].nunique() == 1:
        return data[target].iloc[0]
    if not attrs:
        return data[target].mode()[0]
    best = max(attrs, key=lambda a: info_gain(data, a))
    tree = {best: {}}
    for v, subset in data.groupby(best):
        tree[best][v] = id3(subset, [a for a in attrs if a != best])
    return tree

def classify(tree, sample):
    if not isinstance(tree, dict):
        return tree
    attr = next(iter(tree))
    return classify(tree[attr][sample[attr]], sample)

def print_tree(tree, indent=""):
    if not isinstance(tree, dict):
        print(indent + "->", tree); return
    attr = next(iter(tree))
    for v, sub in tree[attr].items():
        print(f"{indent}{attr} = {v}"); print_tree(sub, indent + "    ")

attributes = [c for c in df.columns if c != target]
print("\nEntropy of dataset:", round(entropy(df[target]), 4))
for a in attributes:
    print(f"Gain({a}) = {info_gain(df, a):.4f}")

tree = id3(df, attributes)
print("\nDecision tree:"); print_tree(tree)

# Block 8: Evaluate + answer queries
correct = sum(classify(tree, r) == r[target] for _, r in df.iterrows())
print(f"\nTraining accuracy: {correct}/{len(df)}")
queries = [
    {"Outlook": "Sunny", "Temperature": "Cool", "Humidity": "High", "Wind": "Strong"},
    {"Outlook": "Overcast", "Temperature": "Hot", "Humidity": "High", "Wind": "Weak"},
    {"Outlook": "Rain", "Temperature": "Mild", "Humidity": "High", "Wind": "Strong"},
]
for q in queries:
    print(q, "=> PlayTennis:", classify(tree, q))

# Block 9: Visualize (sklearn tree with entropy criterion)
from sklearn.tree import DecisionTreeClassifier, plot_tree
Xd = pd.get_dummies(df[attributes])
clf = DecisionTreeClassifier(criterion="entropy").fit(Xd, df[target])
plt.figure(figsize=(12, 6)); plot_tree(clf, feature_names=Xd.columns, class_names=clf.classes_, filled=True)
plt.title("Decision tree (entropy)"); plt.show()

print("Conclusion: Outlook has the highest information gain, so it is the root node.")
