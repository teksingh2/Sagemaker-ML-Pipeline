import json
import pathlib
import tarfile
import xgboost
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score

if __name__ == "__main__":
    # Load model
    model_path = "/opt/ml/processing/model/model.tar.gz"
    with tarfile.open(model_path) as tar:
        tar.extractall(path=".")
    
    model = xgboost.Booster()
    model.load_model("xgboost-model")

    # Load test data
    test_data = pd.read_csv("/opt/ml/processing/test/test.csv", header=None)
    y_test = test_data.iloc[:, 0].values
    X_test = test_data.iloc[:, 1:].values
    dtest = xgboost.DMatrix(X_test)

    # Predict and Evaluate
    predictions = model.predict(dtest)
    auc = roc_auc_score(y_test, predictions)
    acc = accuracy_score(y_test, (predictions > 0.5).astype(int))

    # Save metrics for SageMaker Condition Step and Model Registry
    report_dict = {
        "classification_metrics": {
            "auc": {"value": auc, "standard_deviation": "NaN"},
            "accuracy": {"value": acc, "standard_deviation": "NaN"},
        },
    }

    output_dir = "/opt/ml/processing/evaluation"
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    evaluation_path = f"{output_dir}/evaluation.json"
    with open(evaluation_path, "w") as f:
        f.write(json.dumps(report_dict))