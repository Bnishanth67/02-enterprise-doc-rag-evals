# Public API Rate Limiting & Auth Specification

## Token Bucket Tiers
Standard tier clients are capped at 100 requests per minute with a burst of 20. Enterprise tier clients receive 1,200 requests per minute and dedicated webhook retries.

## Retry & Backoff Behavior
Clients receiving HTTP 429 Too Many Requests must honor the `Retry-After` header and use exponential backoff with jitter starting at 500 ms.
