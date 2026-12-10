# Security Policy

## Scope

This policy covers:
- The **`binml`** Python package and CLI (`binml/`).
- The **Roman·BinML Live Galactic Bulge Broker & Observatory Dashboard** (`broker/`, deployed at `roman.bramhaand.com`).
- The **BinML v2** training/simulation utilities (`pipeline/v2/`, `scripts/`, `deploy/`).

## Reporting a Vulnerability

If you discover a security issue (e.g., XSS, rate-limit bypass, authentication flaw, CSV/XML injection, denial-of-service vector, or credential exposure):

1. **Please do NOT open a public GitHub issue** for active exploits against the live Observatory endpoint.
2. Use GitHub's private **Security Advisories** feature (`Security → Advisories → Report a vulnerability` on `kunalb541/BinML`) or email the maintainer listed in `CITATION.cff` / `paper/paper.tex`.
3. Include a minimal reproduction, affected endpoint or file/line, and impact summary.

We aim to acknowledge reports within 48 hours and publish a verified patch and advisory promptly.

## Production Hardening Baseline

See [`docs/operations_security_scaling.md`](docs/operations_security_scaling.md) for the broker's defense-in-depth configuration (`BINML_ADMIN_TOKEN`, CORS origin lockdown, bounded per-IP rate limiting, 3 MB streaming payload cap, Nginx `limit_req` + `limit_conn`, Cloudflare Real-IP + WAF, CSP headers, and zero AWS credentials on the web host).
