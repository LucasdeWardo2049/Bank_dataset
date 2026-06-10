# Artifact Registry Notes

Use Artifact Registry to store the Docker image used by Cloud Run.

Create a Docker repository:

```bash
gcloud artifacts repositories create "$GAR_REPOSITORY" \
  --repository-format=docker \
  --location="$GAR_LOCATION" \
  --description="Bank marketing prediction images"
```

Configure local Docker authentication:

```bash
gcloud auth configure-docker "$GAR_LOCATION-docker.pkg.dev"
```

Image URI format:

```bash
$GAR_LOCATION-docker.pkg.dev/$GCP_PROJECT_ID/$GAR_REPOSITORY/$GCP_SERVICE_NAME:TAG
```

Cost control:

- Delete old images after demos.
- Keep only the latest few tags.
- Avoid storing large notebook outputs in the image.

