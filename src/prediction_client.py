
import os
import json
import math
import boto3

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

NUMERIC_FEATURES = FEATURES[1:]


def validate_reading(reading):

    if not isinstance(reading, dict):
        raise ValueError("Input must be a dictionary.")

    missing = [key for key in FEATURES if key not in reading]
    extra = [key for key in reading if key not in FEATURES]

    if missing:
        raise ValueError(f"Missing fields: {missing}")

    if extra:
        raise ValueError(f"Unexpected fields: {extra}")

    if reading["Type"] not in ["L", "M", "H"]:
        raise ValueError("Type must be L, M, or H.")

    for key in NUMERIC_FEATURES:

        value = reading[key]

        if isinstance(value, bool):
            raise ValueError(f"{key} must be numeric.")

        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be numeric.")

        if not math.isfinite(number):
            raise ValueError(f"{key} must be finite.")

    return True


def predict(reading):

    validate_reading(reading)

    endpoint_name = os.environ["SAGEMAKER_ENDPOINT_NAME"]
    region = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")

    runtime = boto3.client(
        "sagemaker-runtime",
        region_name=region
    )

    response = runtime.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps({"instances": [reading]})
    )

    result = json.loads(response["Body"].read().decode("utf-8"))

    prediction = int(result["predictions"][0])

    return {
        "prediction": prediction,
        "result": (
            "Machine failure predicted"
            if prediction == 1
            else "No machine failure predicted"
        ),
        "model_version": result["model_version"]
    }
