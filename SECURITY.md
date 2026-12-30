# Security Policy

## Scope

This policy covers:
- The **`binml`** Python package and CLI (`binml/`).
- The [Bramhaand dashboard](https://www.bramhaand.com/), API and ingestion worker (`broker/`) for live Rubin alerts, the Roman commissioning archive and synthetic Roman replay.
- The Roman and Rubin pipelines and deployment utilities (`pipeline/`, `scripts/`, `deploy/`).

## Reporting a Vulnerability

If you discover a security issue (e.g., XSS, rate-limit bypass, authentication flaw, CSV/XML injection, denial-of-service vector, or credential exposure):

1. Keep security reports private. Exclude credentials, private data and access links from reproductions.
2. Use the repository’s private vulnerability reporting option when available, or contact the corresponding author listed in `paper/paper.tex`.
3. Include a minimal reproduction, affected endpoint or file/line, and impact summary.

We aim to acknowledge reports within 48 hours and publish a verified patch and advisory promptly.

## Production Hardening Baseline

See the [operations guide](docs/operations_security_scaling.md) for web and worker isolation, admin authentication, request limits, content security policies and backup practices. The guide lists optional edge services separately from the deployed configuration.
