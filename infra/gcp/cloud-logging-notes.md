# Cloud Logging Notes

Cloud Run writes container stdout and stderr to Cloud Logging automatically.

View logs:

```bash
gcloud run services logs read "$GCP_SERVICE_NAME" \
  --project "$GCP_PROJECT_ID" \
  --region "$GCP_REGION" \
  --limit 100
```

In the Google Cloud Console:

1. Open Cloud Run.
2. Select the service.
3. Open the Logs tab.

Cost control:

- Keep logs concise.
- Avoid logging full request payloads with customer data.
- Configure log retention if the project becomes long-lived.

