# Security Policy

## Secrets

Secrets are never stored in Git repositories, not even in private ones. Use the company vault and load secrets
at runtime. If a secret is committed by accident, treat it as leaked: rotate it immediately and report it in
`#security` even if the commit was never pushed.

## Access

Production access is granted per team through the access portal and expires after 12 hours. Permanent production
access is not granted to anyone, including team leads. All production sessions are recorded.

## Laptops

Company laptops must use full-disk encryption and lock the screen after 5 minutes of inactivity. A lost or stolen
laptop must be reported to IT within 24 hours so it can be wiped remotely.

## Dependencies

New third-party dependencies must have a license from the approved list (MIT, Apache-2.0, BSD). GPL-licensed
libraries need approval from the legal team. Dependency vulnerability scans run nightly, and critical findings
must be fixed within 7 days.
