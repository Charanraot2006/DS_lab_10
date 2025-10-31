import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
{"id": "18404", "variant": "standard",
    "title": "Full Heart Disease Analysis and PCA Python Code"}
# ===============================
# Heart Disease Data Analysis + PCA + Model Building
# ===============================


# -------------------------------
# Step 1: Load the dataset
# -------------------------------
df = pd.read_csv("heart.csv")
print("✅ Dataset loaded successfully — Shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())

# -------------------------------
# Step 2: Data Info and Summary
# -------------------------------
print("\nDataset Info:")
print(df.info())
print("\nSummary Statistics:")
print(df.describe())

# Check for missing values
print("\nMissing Values:\n", df.isnull().sum())

# -------------------------------
# Step 3: Basic EDA
# -------------------------------
# Target column
target_col = "HeartDisease"

# Correlation Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

# Distribution of target
plt.figure(figsize=(5, 4))
sns.countplot(x=target_col, data=df)
plt.title("Heart Disease Distribution")
plt.show()

# Histogram for numeric columns
df.hist(bins=20, figsize=(12, 8))
plt.suptitle("Feature Distributions", fontsize=14)
plt.show()

# -------------------------------
# Step 4: Data Preprocessing
# -------------------------------
X = df.drop(columns=[target_col])
y = df[target_col]

# Convert categorical variables to dummy variables
X = pd.get_dummies(X, drop_first=True)
print("\nShape after one-hot encoding:", X.shape)

# Handle missing values (if any)
imputer = SimpleImputer(strategy='median')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# -------------------------------
# Step 5: PCA
# -------------------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(7, 6))
for label in np.unique(y):
    plt.scatter(X_pca[y == label, 0], X_pca[y == label, 1],
                label=str(label), alpha=0.7)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA Projection (2 Components)")
plt.legend()
plt.show()

print("Explained Variance Ratio:", pca.explained_variance_ratio_)

# -------------------------------
# Step 6: Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42, stratify=y
)

# -------------------------------
# Step 7: Model Training
# -------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, preds)
    roc_auc = roc_auc_score(y_test, probs)

    print(f"\n🔹 {name} Results:")
    print("Accuracy:", round(acc, 4))
    print("ROC AUC:", round(roc_auc, 4))
    print("Classification Report:\n", classification_report(y_test, preds))
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))

# -------------------------------
# Step 8: ROC Curve
# -------------------------------
plt.figure(figsize=(8, 6))
for name, model in models.items():
    probs = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, probs)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")

plt.plot([0, 1], [0, 1], '--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")
plt.legend()
plt.show()

# -------------------------------
# Step 9: Cross Validation
# -------------------------------
cv_scores = cross_val_score(
    LogisticRegression(max_iter=1000), X_scaled, y, cv=5)
print("\n5-Fold Cross-Validation Accuracy (Logistic Regression):")
print(cv_scores)
print("Mean Accuracy:", round(cv_scores.mean(), 4))

# -------------------------------
# Step 10: Summary
# -------------------------------
print("\n✅ Summary:")
print("- Dataset shape:", df.shape)
print("- Target column:", target_col)
print("- Logistic Regression Accuracy:",
      round(models['Logistic Regression'].score(X_test, y_test), 4))
print("- Random Forest Accuracy:",
      round(models['Random Forest'].score(X_test, y_test), 4))
print("- PCA Explained Variance Ratio:", pca.explained_variance_ratio_)
