# Cloud Run Notes

Deploy manually:

```bash
IMAGE_URI="$GAR_LOCATION-docker.pkg.dev/$GCP_PROJECT_ID/$GAR_REPOSITORY/$GCP_SERVICE_NAME:latest"

gcloud run deploy "$GCP_SERVICE_NAME" \
  --image "$IMAGE_URI" \
  --project "$GCP_PROJECT_ID" \
  --region "$GCP_REGION" \
  --platform managed \
  --allow-unauthenticated \
  --port 8080 \
  --cpu 1 \
  --memory 1Gi \
  --min-instances 0 \
  --max-instances 2 \
  --timeout 300
```

Access mode:

- Use `--allow-unauthenticated` for a public demo.
- Remove it and configure IAM if the API should be private.

Runtime settings:

- `min-instances=0` keeps idle cost low.
- `max-instances=2` limits surprise scaling.
- `1 CPU` and `1Gi` memory are enough for this small tabular model demo.

