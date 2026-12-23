import os
import glob
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

feature_columns = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

target_column = "Machine failure"

train_directory = os.environ["SM_CHANNEL_TRAIN"]
validation_directory = os.environ["SM_CHANNEL_VALIDATION"]

train_file = glob.glob(
    os.path.join(train_directory, "*.csv")
)[0]

validation_file = glob.glob(
    os.path.join(validation_directory, "*.csv")
)[0]

train_data = pd.read_csv(train_file)
validation_data = pd.read_csv(validation_file)

X_train = train_data[feature_columns]
y_train = train_data[target_column]

X_validation = validation_data[feature_columns]
y_validation = validation_data[target_column]

print("Training records:", len(X_train))
print("Validation records:", len(X_validation))

categorical_features = ["Type"]

numerical_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)


model = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight=None,
                n_jobs=-1
            )
        )
    ]
)


print("Starting Random Forest training...")

model.fit(X_train, y_train)

print("Training completed successfully.")

validation_predictions = model.predict(X_validation)

metrics = {
    "model_name": "Random Forest",
    "validation_records": int(len(y_validation)),
    "accuracy": float(
        accuracy_score(y_validation, validation_predictions)
    ),
    "precision": float(
        precision_score(
            y_validation,
            validation_predictions,
            zero_division=0
        )
    ),
    "recall": float(
        recall_score(
            y_validation,
            validation_predictions,
            zero_division=0
        )
    ),
    "f1_score": float(
        f1_score(
            y_validation,
            validation_predictions,
            zero_division=0
        )
    ),
    "confusion_matrix": confusion_matrix(
        y_validation,
        validation_predictions
    ).tolist()
}

print("VALIDATION RESULTS")
print(json.dumps(metrics, indent=4))


model_directory = os.environ.get(
    "SM_MODEL_DIR",
    "/opt/ml/model"
)

os.makedirs(model_directory, exist_ok=True)

joblib.dump(
    model,
    os.path.join(model_directory, "model.joblib")
)

with open(
    os.path.join(model_directory, "training_metrics.json"),
    "w"
) as file:
    json.dump(metrics, file, indent=4)

print("Model and validation metrics saved.")
print("Model directory:", model_directory)
