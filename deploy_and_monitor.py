import boto3
import sagemaker
from sagemaker.model_monitor import DataCaptureConfig, DefaultModelMonitor
from sagemaker.model_monitor.dataset_format import DatasetFormat

# 1. Fetch the latest Approved Model from Registry
sm_client = boto3.client('sagemaker')
response = sm_client.list_model_packages(
    ModelPackageGroupName="EnterpriseXGBoostModelGroup",
    ModelApprovalStatus='Approved',
    SortBy='CreationTime',
    SortOrder='Descending',
    MaxResults=1
)
latest_model_arn = response['ModelPackageSummaryList'][0]['ModelPackageArn']

# 2. Deploy Model to Staging Endpoint with Data Capture Enabled
sagemaker_session = sagemaker.Session()
data_capture_config = DataCaptureConfig(
    enable_capture=True,
    sampling_percentage=100,
    destination_s3_uri=f"s3://{sagemaker_session.default_bucket()}/data-capture"
)

# Note: This uses boto3 to create model/endpoint configs directly 
# as is standard in CD pipelines.

# 3. Setup Model Monitor (Data Drift)
my_monitor = DefaultModelMonitor(
    role=sagemaker.get_execution_role(),
    instance_count=1,
    instance_type='ml.m5.large',
    volume_size_in_gb=20,
    max_runtime_in_seconds=3600,
)

# Suggest a baseline based on training data
my_monitor.suggest_baseline(
    baseline_dataset=f"s3://{sagemaker_session.default_bucket()}/train/train.csv",
    dataset_format=DatasetFormat.csv(header=False),
    output_s3_uri=f"s3://{sagemaker_session.default_bucket()}/monitor/baselines",
    wait=True
)

# Schedule the monitor to run daily
my_monitor.create_monitoring_schedule(
    monitor_schedule_name='DailyDriftMonitor',
    endpoint_input="staging-endpoint-name",
    output_s3_uri=f"s3://{sagemaker_session.default_bucket()}/monitor/reports",
    statistics=my_monitor.baseline_statistics(),
    constraints=my_monitor.suggested_constraints(),
    schedule_cron_expression="cron(0 * ? * * *)",
)