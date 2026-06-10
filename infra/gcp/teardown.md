# Teardown

Run these commands after the demo to avoid ongoing cost.

Delete Cloud Run service:

```bash
gcloud run services delete "$GCP_SERVICE_NAME" \
  --project "$GCP_PROJECT_ID" \
  --region "$GCP_REGION" \
  --quiet
```

Delete container images:

```bash
gcloud artifacts docker images list \
  "$GAR_LOCATION-docker.pkg.dev/$GCP_PROJECT_ID/$GAR_REPOSITORY"
```

Delete the Artifact Registry repository if it is no longer needed:

```bash
gcloud artifacts repositories delete "$GAR_REPOSITORY" \
  --project "$GCP_PROJECT_ID" \
  --location "$GAR_LOCATION" \
  --quiet
```

Cost checklist:

- Keep Cloud Run `min-instances=0`.
- Limit `max-instances`.
- Delete old Artifact Registry images.
- Remove the Cloud Run service after demos.
- Configure a Budget Alert in Google Cloud Billing.
- Avoid Cloud SQL, GKE, external load balancers, and NAT Gateways for this demo.

