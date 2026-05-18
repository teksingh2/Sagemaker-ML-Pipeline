# SageMaker ML Pipeline

Short repository for a SageMaker model training and deployment pipeline.

**Project structure**
- `pipeline.py`: main pipeline definition and orchestration.
- `deploy_and_monitor.py`: deployment and monitoring helpers.
- `scripts/preprocess.py`: preprocessing steps.
- `scripts/evaluate.py`: evaluation utilities.

**Prerequisites**
- Python 3.8+
- AWS credentials configured (`aws configure`) with permissions for SageMaker, S3, CodePipeline, CodeBuild, CodeCommit, CodeDeploy, EventBridge, and CloudWatch.

**Quickstart**
- Inspect `pipeline.py` and adjust configuration.
- Run the pipeline upsert locally for quick testing:

```bash
python -c "from pipeline import pipeline; pipeline.upsert()"
```

**CI/CD & Automated Rollback**
To fully realize the CI/CD and automated rollback components mentioned in Option B, the Python code above must be wrapped in Amazon SageMaker Projects (which spins up AWS CodePipeline, CodeBuild, and CodeCommit/GitHub).

CI (Continuous Integration): A GitHub Action or AWS CodeBuild job triggers when you push changes to `pipeline.py`. It runs unit tests and executes `pipeline.upsert()`.

CD (Continuous Deployment): An AWS EventBridge rule listens for SageMaker Model Package State Change (PendingManualApproval -> Approved).

Staging -> Prod Promotion: The CD pipeline deploys the approved model to a Staging Endpoint. An integration test runs. If it passes, a manual approval step in AWS CodePipeline halts deployment. Once clicked, it executes AWS CodeDeploy to update the Production Endpoint using a Blue/Green or Canary deployment strategy, which enables the automated rollback if CloudWatch drift alarms trigger.

**Notes**
- Use SageMaker Projects to provision the full CI/CD infra if you want one-click creation of pipelines and monitoring resources.
- This repo contains the core pipeline logic; CI/CD orchestration and infra-as-code are out-of-scope here but outlined above.

**Next steps**
- Add a `requirements.txt` or `pyproject.toml`.
- Create unit tests and CI jobs that call `pipeline.upsert()`.
- If you want, I can scaffold the GitHub Actions workflow or a sample SageMaker Projects template.
