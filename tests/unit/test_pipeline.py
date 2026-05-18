import os
import sys
import pytest
from unittest.mock import patch, MagicMock

# Add the root directory to path to import pipeline
sys.path.append(os.path.join(os.path.dirname(__file__), '../../'))

@patch('sagemaker.Session')
@patch('sagemaker.get_execution_role')
@patch('boto3.Session')
def test_pipeline_definition(mock_boto3_session, mock_get_role, mock_sagemaker_session):
    """Test that the pipeline graph constructs correctly and has the expected steps."""
    
    # 1. Setup Mock AWS Configuration 
    mock_boto3_session.return_value.region_name = 'us-east-1'
    mock_get_role.return_value = 'arn:aws:iam::111122223333:role/fake-sagemaker-role'
    mock_sagemaker_session.return_value.default_bucket.return_value = 'fake-test-bucket'

    # 2. Import pipeline after mocking AWS calls to prevent boto3 side-effects
    import pipeline
    
    # 3. Asserts
    # Validate Pipeline parameters
    expected_params = [
        "InputData", 
        "ProcessingInstanceCount", 
        "TrainingInstanceType", 
        "ModelApprovalStatus", 
        "AUCThreshold"
    ]
    actual_params = [p.name for p in pipeline.pipeline.parameters]
    for param in expected_params:
        assert param in actual_params, f"Missing parameter {param}"

    # Validate Steps are present in the DAG
    step_names = [s.name for s in pipeline.pipeline.steps]
    assert "PreprocessData" in step_names
    assert "HyperparameterTuning" in step_names
    assert "EvaluateModel" in step_names
    assert "CheckAUCThreshold" in step_names

