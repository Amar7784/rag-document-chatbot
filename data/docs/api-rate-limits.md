# HTTP API and Rate Limits

## Authentication

Every API request needs a secret API key in the Authorization header as a Bearer token. Keys are created in Settings > API keys. Each key can be limited to read-only access.

## Rate limits

- Ingestion endpoint (/v1/events): 1,000 requests per second per workspace, with up to 500 events per request.
- Query endpoint (/v1/query): 60 requests per minute on Starter and Team, 300 requests per minute on Business and Enterprise.
- Export endpoint (/v1/export): 10 requests per hour.

When a limit is exceeded the API returns HTTP 429 with a Retry-After header that says how many seconds to wait.

## Webhooks

Webhooks can notify your server when an alert fires. Each delivery is signed with an HMAC-SHA256 signature in the X-Acme-Signature header. Failed deliveries are retried up to 5 times with exponential backoff.
