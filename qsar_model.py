
import pandas as pd
import joblib

from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
from sklearn.inspection import permutation_importance

# 1. Load experimental dataset
file_path = r"C:\Users\HP\OneDrive\Desktop\delaney-processed.csv"
df = pd.read_csv(file_path)

target_column = "measured log solubility in mols per litre"

# 2. Calculate molecular descriptors
def calculate_descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    return [
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Descriptors.TPSA(mol),
        Lipinski.NumHDonors(mol),
        Lipinski.NumHAcceptors(mol),
        rdMolDescriptors.CalcNumRotatableBonds(mol),
        rdMolDescriptors.CalcNumRings(mol),
        rdMolDescriptors.CalcFractionCSP3(mol),
        rdMolDescriptors.CalcNumAromaticRings(mol)
    ]

feature_names = [
    "Molecular Weight",
    "LogP",
    "TPSA",
    "HBD",
    "HBA",
    "Rotatable Bonds",
    "Number of Rings",
    "Fraction Csp3",
    "Aromatic Rings"
]

records = []

for _, row in df.iterrows():
    descriptors = calculate_descriptors(row["smiles"])

    if descriptors is not None and pd.notna(row[target_column]):
        records.append(descriptors + [row[target_column]])

data = pd.DataFrame(records, columns=feature_names + ["Experimental Solubility"])

X = data[feature_names]
y = data["Experimental Solubility"]

# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 4. Train Random Forest model
model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    min_samples_leaf=2,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Feature Importance Analysis
importance = pd.DataFrame({
    "Descriptor": feature_names,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== Molecular Feature Importance =====")
print(importance.to_string(index=False))
# 5-Fold Cross-Validation
cv_scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring="r2"
)

print("\n===== 5-Fold Cross-Validation =====")
print("R2 scores:", cv_scores.round(3))
print("Mean R2:", round(cv_scores.mean(), 3))
print("Standard Deviation:", round(cv_scores.std(), 3))
# 5. Evaluate model on unseen test data
predictions = model.predict(X_test)
# Permutation Importance on unseen test data
perm = permutation_importance(
    model,
    X_test,
    y_test,
    n_repeats=10,
    random_state=42,
    scoring="r2"
)

perm_results = pd.DataFrame({
    "Descriptor": feature_names,
    "Importance": perm.importances_mean,
    "Std": perm.importances_std
})

perm_results = perm_results.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== Permutation Importance (Test Set) =====")
print(perm_results.to_string(index=False))

r2 = r2_score(y_test, predictions)
rmse = root_mean_squared_error(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)

print("\n===== ChemPilot QSAR Results =====")
print("Valid molecules:", len(data))
print("Training molecules:", len(X_train))
print("Testing molecules:", len(X_test))
print("R2 Score:", round(r2, 3))
print("RMSE:", round(rmse, 3))
print("MAE:", round(mae, 3))

# 6. Save trained model
output_path = r"C:\Users\HP\OneDrive\Desktop\chempilot_qsar_model.joblib"
joblib.dump(
    {"model": model, "feature_names": feature_names},
    output_path
)

print("\nModel saved successfully!")
print("File:", output_path)
