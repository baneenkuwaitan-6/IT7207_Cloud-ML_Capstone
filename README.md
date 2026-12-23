# IT7207 Capstone — Predictive Maintenance Prototype

## Project Overview
This prototype helps Bahrain Polytechnic workshop technicians identify potential equipment failures from six sensor readings (0 = No failure, 1 = Failure). The pipeline prepares the data, trains a classifier in AWS SageMaker, deploys the saved model artifact for cloud inference, and validates inputs through a Python client before invoking AWS.

## Dataset Citation & Verification
- Source: UCI AI4I 2020 Predictive Maintenance Dataset (ai4i2020.csv), 10,000 synthetic records.
- DOI / License: 10.24432/C5HS5C — CC BY 4.0 ([UCI Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset))
- SHA-256 Checksum: Recorded in data/dataset_checksum.txt (F602454C133D7B85F0B90F7FF4C8D2B9E450CD5583536EE4DA93D7EDA43F3292)

### Data Dictionary
| Column | Role | Values / Unit |
| :--- | :--- | :--- |
| Type | Input | Categorical (L, M, H) |
| Air temperature [K]` | Input | Numeric (Kelvin) |
| Process temperature [K] | Input | Numeric (Kelvin) |
| Rotational speed [rpm] | Input | Numeric (rpm) |
| Torque [Nm] | Input | Numeric (Nm) |
| Tool wear [min] | Input | Numeric (minutes) |
| Machine failure | Target | Binary (0 = No failure, 1 = Failure) |

Excluded columns (identifiers / data leakage): UDI/UID, Product ID, TWF, HDF, PWF, OSF, and RNF.

## Repository Contents
- notebook/IT7207_Capstone.ipynb — End-to-end notebook covering EDA, splitting, training, deployment, testing, and evaluation.
- data/ — ai4i2020.csv, dataset_checksum.txt, sagemaker_train.csv, and sagemaker_validation.csv.
- src/ — train_sagemaker.py (SageMaker training script), inference.py (inference handler), and prediction_client.py (client with local input validation).
- models/ — model_metadata.json and training_metrics.json.
- results/ — final_evaluation.json, local_test_predictions.csv, and sagemaker_deployed_test_predictions.csv.
- evidence/ — deployment_evidence.json, plot1_failure_distribution.png, and plot2_tool_wear_by_failure.png.
- requirements.txt — Python package dependencies.

## Environment & Configuration
- **Python Version:** 3.10.20
- **Dependencies:** Install via pip install -r requirements.txt
- **AWS Placeholders (configure before running):**
  - Region: us-east-1
  - S3 Bucket: <S3_BUCKET>
  - Execution Role: <EXECUTION_ROLE_ARN>
  - S3 Prefix: capstone-ai4i-2020

## How to Reproduce
1. Prepare & Train: Run notebooks/IT7207_Capstone.ipynb to verify data/ai4i2020.csv, generate the 70/15/15 stratified split, upload sagemaker_train.csv and sagemaker_validation.csv to s3://<S3_BUCKET>/capstone-ai4i-2020/, and train using src/train_sagemaker.py.
2. Deploy: Create the SageMaker model from the saved model archive (sagemaker_trained_model.tar.gz) and inference code archive (inference_code.tar.gz), then deploy via real time endpoint.
3. Predict: Run src/prediction_client.py with raw sensor readings. Valid inputs return the predicted class (0/1) and model_version; invalid inputs (missing field, unsupported Type, non-numeric, or non-finite values like inf/NaN) are rejected locally before calling AWS.

## Results Summary
- **Validation Metrics:** See (models/training_metrics.json — 1,500 records)
  {
    "model_name": "Random Forest",
    "validation_records": 1500,
    "accuracy": 0.9813333333333333,
    "precision": 0.8709677419354839,
    "recall": 0.5294117647058824,
    "f1_score": 0.6585365853658537,
    "confusion_matrix": [[[1445, 4], [24, 27]]
}
- **Held-Out Test Evaluation:** See final_evaluation.json
  - Accuracy: 0.9813333333333333
  - Precision (Class 1): 0.896551724137931
  - Recall (Class 1): 0.5098039215686274
  - F1-Score (Class 1): 0.65
- **Consistency Check:** Compared matching cases between results/local_test_predictions.csv and results/sagemaker_deployed_test_predictions.csv.
  
## Limitations
- The AI4I 2020 dataset is synthetic and predicts current-record failure (0/1), not future days to failure.
- Random stratified splitting of synthetic records may overestimate real-world workshop performance.
- Academic prototype only not validated on live physical machinery.

## Cleanup
1. Deleted the SageMaker endpoint.
2. Exported all notebook outputs, artifacts, and screenshots locally.
3. Completed the AWS Academy sandbox End Lab procedure.

## Acknowledgements
- UCI Machine Learning Repository (ai4i2020.csv, CC BY 4.0).
- AI assistance approved by Mr. Abdullah Alsenan was used strictly for debugging and code troubleshooting.
