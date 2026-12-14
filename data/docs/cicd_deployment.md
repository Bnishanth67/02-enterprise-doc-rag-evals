# CI/CD & Container Deployment Standards

## Container Hardening
All production microservices must ship as multi-stage Docker images running as a non-root user, exposing `/health` and `/metrics` endpoints on port 8000.

## Release Gates
Pull requests cannot merge to `main` unless `pytest` unit tests pass with at least 80% coverage, ruff linting reports zero errors, and a staging smoke test succeeds.
