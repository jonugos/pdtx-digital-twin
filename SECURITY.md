# Security Policy

## Reporting a Vulnerability

Please do not open public issues for sensitive vulnerabilities.

Report security concerns privately to the maintainers with:

1. Affected component and file path.
2. Reproduction steps.
3. Impact assessment.
4. Suggested mitigation (if available).

Until a dedicated security inbox is published, contact the maintainer directly through private channel.

## Scope

This policy covers:

1. API authentication/authorization flaws.
2. Data exposure risks.
3. Dependency vulnerabilities with exploitability in this repo.
4. Unsafe defaults that can leak sensitive data in real deployments.

## Out of Scope

1. Hypothetical issues without a reproducible path.
2. Sandbox/demo-only behavior with no security impact.
3. Upstream vulnerabilities with no usage path in this project.

## Response Expectations

Maintainers aim to:

1. Acknowledge receipt within 5 business days.
2. Confirm triage status and severity.
3. Ship a fix or mitigation plan for valid findings.

## Deployment Security Notes

This repository is research/prototyping oriented by default. Before production-like deployment:

1. Enforce strong credential management and secret rotation.
2. Restrict CORS origins and network exposure.
3. Harden database access and backups.
4. Apply least-privilege roles and audit log review.
5. Add external penetration and threat-model review.
