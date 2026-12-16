from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
CHART_DIR = BASE_DIR / "results" / "charts"

CHART_DIR.mkdir(parents=True, exist_ok=True)

# Load datasets
train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

# Dataset overview
print("Training dataset:", train.shape)
print("Testing dataset:", test.shape)

print("\nDataset information:")
train.info()

print("\nMissing values:")
print(train.isnull().sum())

print("\nDuplicate records:")
print(train.duplicated().sum())

print("\nTarget distribution:")
print(train["attrition"].value_counts())

print("\nTarget percentages:")
print(train["attrition"].value_counts(normalize=True) * 100)

# Target distribution chart
sns.countplot(data=train, x="attrition")
plt.title("Employee Attrition Distribution")
plt.tight_layout()
plt.savefig(CHART_DIR / "attrition_distribution.png",
            dpi=300)
plt.close()

# Encode target for analysis
analysis = train.copy()

analysis["attrition"] = analysis["attrition"].map({
    "Yes": 1,
    "No": 0
})

# Numerical feature correlations
numeric = analysis.select_dtypes(include="number")
numeric = numeric.drop(columns=["id"])

plt.figure(figsize=(16, 12))
sns.heatmap(numeric.corr(), cmap="coolwarm", center=0)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(CHART_DIR / "correlation_heatmap.png",
            dpi=300)
plt.close()

# Attrition by working mode
work_mode = (
    analysis.groupby("work_mode")["attrition"]
    .mean() * 100
)

work_mode.plot(kind="bar", color="steelblue")
plt.title("Attrition Rate by Working Mode")
plt.ylabel("Attrition Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(CHART_DIR / "work_mode_attrition.png",
            dpi=300)
plt.close()

print("\nEDA completed successfully.")