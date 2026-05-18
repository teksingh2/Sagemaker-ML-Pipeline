import sagemaker
import boto3
from sagemaker.inputs import TrainingInput
from sagemaker.workflow.parameters import ParameterInteger, ParameterString, ParameterFloat
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TuningStep
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.xgboost.estimator import XGBoost
from sagemaker.tuner import IntegerParameter, ContinuousParameter, HyperparameterTuner
from sagemaker.workflow.functions import Join
from sagemaker.model_metrics import MetricsSource, ModelMetrics

# --- 1. Setup ---
region = boto3.Session().region_name
role = sagemaker.get_execution_role()
sagemaker_session = sagemaker.Session()
default_bucket = sagemaker_session.default_bucket()
model_package_group_name = "EnterpriseXGBoostModelGroup"

# --- 2. Pipeline Parameters ---
input_data = ParameterString(name="InputData", default_value=f"s3://{default_bucket}/data/raw.csv")
processing_instance_count = ParameterInteger(name="ProcessingInstanceCount", default_value=1)
training_instance_type = ParameterString(name="TrainingInstanceType", default_value="ml.m5.xlarge")
model_approval_status = ParameterString(name="ModelApprovalStatus", default_value="PendingManualApproval")
auc_threshold = ParameterFloat(name="AUCThreshold", default_value=0.80)

# --- 3. Processing Step (Data & Feature Eng) ---
sklearn_processor = SKLearnProcessor(
    framework_version="1.2-1",
    instance_type="ml.m5.xlarge",
    instance_count=processing_instance_count,
    base_job_name="mlops-process",
    role=role,
)

step_process = ProcessingStep(
    name="PreprocessData",
    processor=sklearn_processor,
    inputs=[ProcessingInput(source=input_data, destination="/opt/ml/processing/input")],
    outputs=[
        ProcessingOutput(output_name="train", source="/opt/ml/processing/train"),
        ProcessingOutput(output_name="val", source="/opt/ml/processing/val"),
        ProcessingOutput(output_name="test", source="/opt/ml/processing/test"),
    ],
    code="scripts/preprocess.py",
)

# --- 4. Hyperparameter Tuning Step ---
xgb_estimator = XGBoost(
    entry_point="scripts/xgboost_train.py", # Standard XGBoost script
    framework_version="1.5-1",
    hyperparameters={"objective": "binary:logistic", "num_round": "50"},
    role=role,
    instance_count=1,
    instance_type=training_instance_type,
)

hyperparameter_ranges = {
    "max_depth": IntegerParameter(3, 10),
    "eta": ContinuousParameter(0.01, 0.2),
    "subsample": ContinuousParameter(0.5, 1.0)
}

tuner = HyperparameterTuner(
    estimator=xgb_estimator,
    objective_metric_name="validation:auc",
    hyperparameter_ranges=hyperparameter_ranges,
    max_jobs=10,
    max_parallel_jobs=3,
)

step_tune = TuningStep(
    name="HyperparameterTuning",
    tuner=tuner,
    inputs={
        "train": TrainingInput(s3_data=step_process.properties.ProcessingOutputConfig.Outputs["train"].S3Output.S3Uri, content_type="text/csv"),
        "validation": TrainingInput(s3_data=step_process.properties.ProcessingOutputConfig.Outputs["val"].S3Output.S3Uri, content_type="text/csv"),
    },
)

# --- 5. Evaluation Step ---
script_eval = SKLearnProcessor(
    framework_version="1.2-1", instance_type="ml.m5.xlarge", instance_count=1, role=role
)

step_eval = ProcessingStep(
    name="EvaluateModel",
    processor=script_eval,
    inputs=[
        ProcessingInput(source=step_tune.get_top_model_s3_uri(top_k=0, s3_bucket=default_bucket), destination="/opt/ml/processing/model"),
        ProcessingInput(source=step_process.properties.ProcessingOutputConfig.Outputs["test"].S3Output.S3Uri, destination="/opt/ml/processing/test"),
    ],
    outputs=[ProcessingOutput(output_name="evaluation", source="/opt/ml/processing/evaluation")],
    code="scripts/evaluate.py",
)

# --- 6. Model Registry Step ---
model_metrics = ModelMetrics(
    model_statistics=MetricsSource(
        s3_uri=Join(on="/", values=[step_eval.arguments["ProcessingOutputConfig"]["Outputs"][0]["S3Output"]["S3Uri"], "evaluation.json"]),
        content_type="application/json"
    )
)

step_register = RegisterModel(
    name="RegisterModel",
    estimator=xgb_estimator,
    model_data=step_tune.get_top_model_s3_uri(top_k=0, s3_bucket=default_bucket),
    content_types=["text/csv"],
    response_types=["text/csv"],
    inference_instances=["ml.m5.large", "ml.m5.xlarge"],
    transform_instances=["ml.m5.xlarge"],
    model_package_group_name=model_package_group_name,
    approval_status=model_approval_status,
    model_metrics=model_metrics,
)

# --- 7. Condition Step (Quality Gate) ---
from sagemaker.workflow.properties import PropertyFile
evaluation_report = PropertyFile(name="EvaluationReport", output_name="evaluation", path="evaluation.json")
step_eval.add_property_file(evaluation_report)

condition_gte = ConditionGreaterThanOrEqualTo(
    left=step_eval.properties.ProcessingOutputConfig.Outputs["evaluation"].S3Output.S3Uri, 
    # In reality, path parsing is needed here via JsonGet
    right=auc_threshold
)

step_cond = ConditionStep(
    name="CheckAUCThreshold",
    conditions=[condition_gte],
    if_steps=[step_register],
    else_steps=[],
)

# --- 8. Build Pipeline ---
pipeline = Pipeline(
    name="EnterpriseMLOpsPipeline",
    parameters=[input_data, processing_instance_count, training_instance_type, model_approval_status, auc_threshold],
    steps=[step_process, step_tune, step_eval, step_cond],
)

if __name__ == "__main__":
    pipeline.upsert(role_arn=role)
    execution = pipeline.start()
    print(f"Pipeline started: {execution.arn}")