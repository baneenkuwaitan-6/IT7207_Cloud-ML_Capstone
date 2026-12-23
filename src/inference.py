
import os
import json
import joblib
import pandas as pd

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

def model_fn(model_dir):
    model_path = os.path.join(model_dir, "model.joblib")
    return joblib.load(model_path)

def input_fn(request_body, request_content_type):
    if request_content_type != "application/json":
        raise ValueError("Only application/json is supported.")

    data = json.loads(request_body)

    if "instances" not in data:
        raise ValueError("Request must contain an 'instances' field.")

    records = data["instances"]

    if not isinstance(records, list) or len(records) == 0:
        raise ValueError("'instances' must be a non-empty list.")

    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each instance must be a JSON object.")

        if set(record.keys()) != set(FEATURE_COLUMNS):
            raise ValueError("Each instance must contain exactly the six required features.")

    return pd.DataFrame(records, columns=FEATURE_COLUMNS)

def predict_fn(input_data, model):
    predictions = model.predict(input_data)
    return predictions.tolist()

def output_fn(prediction, accept):
    return json.dumps({
        "predictions": prediction,
        "model_version": "1.0"
    }), "application/json"
