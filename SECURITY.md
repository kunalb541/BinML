# Security Policy

## Scope

This policy covers:
- The **`binml`** Python package and CLI (`binml/`).
- The [Bramhaand dashboard](https://www.bramhaand.com/), API and ingestion worker (`broker/`) for live Rubin alerts and Roman replay.
- The Roman and Rubin pipelines and deployment utilities (`pipeline/`, `scripts/`, `deploy/`).

## Reporting a Vulnerability

If you discover a security issue (e.g., XSS, rate-limit bypass, authentication flaw, CSV/XML injection, denial-of-service vector, or credential exposure):

1. **Please do NOT open a public GitHub issue** for active exploits against the live Observatory endpoint.
2. Use GitHub's private **Security Advisories** feature (`Security → Advisories → Report a vulnerability` on `kunalb541/BinML`) or email the maintainer listed in `CITATION.cff` / `paper/paper.tex`.
3. Include a minimal reproduction, affected endpoint or file/line, and impact summary.

We aim to acknowledge reports within 48 hours and publish a verified patch and advisory promptly.

## Production Hardening Baseline

See the [operations guide](docs/operations_security_scaling.md) for web and worker isolation, admin authentication, request limits, content security policies and backup practices. The guide lists optional edge services separately from the deployed configuration.
