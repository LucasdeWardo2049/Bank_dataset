# IAM Notes

The GitHub Actions service account needs the minimum permissions required to build, push, and deploy.

Recommended roles:

- `roles/artifactregistry.writer`
- `roles/run.admin`
- `roles/iam.serviceAccountUser`
- `roles/logging.viewer` for reading logs, optional for deployment

Service account key option:

```bash
gcloud iam service-accounts create github-cloud-run-deployer \
  --display-name="GitHub Cloud Run Deployer"

gcloud iam service-accounts keys create key.json \
  --iam-account="github-cloud-run-deployer@$GCP_PROJECT_ID.iam.gserviceaccount.com"
```

Store the JSON content as the GitHub secret:

```text
GCP_SERVICE_ACCOUNT_KEY
```

For a stronger setup, replace JSON keys with Workload Identity Federation.

