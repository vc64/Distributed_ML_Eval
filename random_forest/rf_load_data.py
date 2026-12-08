import os

import pandas as pd
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split


# Load the dataset using sklearn; first run will take a while
X, y = fetch_covtype(return_X_y=True, as_frame=True)
print("Data dimensions")
print("Features:", X.shape)  # (581012, 54)
print("Labels:", y.shape)  # (581012,)
print()

# align labels with indices (0-6)
y = y - 1
cover_types = [
    "Spruce/Fir",
    "Lodgepole Pine",
    "Ponderosa Pine",
    "Cottonwood/Willow",
    "Aspen",
    "Douglas-fir",
    "Krummholz",
]

print("Distribution of labels:")
print(y.map(lambda i: cover_types[i]).value_counts())
print()

print("Rows with missing values:", X[pd.isna(X).any(axis=1)].shape)
print("Missing labels:", y[pd.isnull(y)].shape)

# rf doesn't need scaling
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

train_data = X_train.assign(label=y_train)
test_data = X_test.assign(label=y_test)

os.makedirs("data", exist_ok=True)
train_data.to_parquet("data/train_data.parquet", index=False)
test_data.to_parquet("data/test_data.parquet", index=False)
