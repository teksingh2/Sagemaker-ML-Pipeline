import os
import boto3
import pytest
import json

# Integration tests will connect to AWS resources (usually dev/staging environments).

@pytest.mark.integration
def test_sagemaker_endpoint_responds():
    """
    Test that the deployed SageMaker endpoint can receive payload and return predictions.
    This expects the `ENDPOINT_NAME` environment variable to be set by the CI/CD system.
    """
    endpoint_name = os.environ.get("ENDPOINT_NAME")
    if not endpoint_name:
        pytest.skip("ENDPOINT_NAME not set on environment. Skipping integration test.")
    
    runtime_client = boto3.client('sagemaker-runtime', region_name='us-east-1') # Replace with your region

    # Construct a dummy CSV payload (matches what XGBoost expects based on your inference logic)
    # E.g. 5 arbitrary numeric features
    payload = "1.5,2.3,0.0,4.2,5.1"

    response = runtime_client.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType='text/csv',
        Body=payload
    )

    result_str = response['Body'].read().decode('utf-8')
    assert result_str is not None
    assert len(result_str) > 0
    
    # Check that we got back a valid numeric prediction.
    try:
        prediction = float(result_str.strip())
        assert prediction >= 0.0 # Just a generic check
    except ValueError:
        pytest.fail(f"Could not parse prediction result to float: {result_str}")
