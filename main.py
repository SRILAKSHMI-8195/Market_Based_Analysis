import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules

# ---------------------------
# Load Dataset
# ---------------------------
df = pd.read_excel("onlineretail.xlsx")

print("Columns:", df.columns.tolist())
print("Initial shape:", df.shape)
print(df.head())

# ---------------------------
# Data Cleaning
# ---------------------------

# Remove cancelled invoices (if present)
df = df[~df['Invoice'].astype(str).str.startswith('C')]

# Remove missing product names
df = df.dropna(subset=['Description'])

# Remove zero / negative quantity
df = df[df['Quantity'] > 0]

print("After cleaning:", df.shape)

# ---------------------------
# Create Market Basket
# ---------------------------
basket = (
    df.groupby(['Invoice', 'Description'])['Quantity']
      .sum()
      .unstack()
      .fillna(0)
)

# Convert quantity to binary
basket = basket.applymap(lambda x: 1 if x > 0 else 0)

print("Basket shape:", basket.shape)

# ---------------------------
# Apriori Algorithm
# ---------------------------
frequent_itemsets = apriori(
    basket,
    min_support=0.02,
    use_colnames=True
)

print("Frequent itemsets:", frequent_itemsets.shape)

# ---------------------------
# Association Rules
# ---------------------------
rules = association_rules(
    frequent_itemsets,
    metric="confidence",
    min_threshold=0.5
)

rules = rules.sort_values(by='lift', ascending=False)

print(
    rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']]
    .head(10)
)

# ---------------------------
# Export for Power BI
# ---------------------------
frequent_itemsets.to_csv("frequent_itemsets.csv", index=False)
rules.to_csv("association_rules.csv", index=False)

print("✅ CSV files created for Power BI")

# ---------------------------
# Visualization
# ---------------------------
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=rules,
    x='support',
    y='confidence',
    size='lift',
    hue='lift',
    palette='viridis'
)
plt.title("Market Basket Analysis – Association Rules")
plt.show()
