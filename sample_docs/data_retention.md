# Data Retention

## Telemetry

Raw robot telemetry is kept for 90 days in hot storage, then aggregated to one-minute resolution and kept for
two years. Aggregated data older than two years is deleted automatically.

## Customer data

Customer account data is kept for as long as the contract is active, plus 30 days. After that, it is deleted
from production databases; backups containing it expire within a further 35 days.

## Logs

Application logs are kept for 30 days. Audit logs, including production access sessions, are kept for 5 years
because of contractual obligations with industrial customers. Logs must never contain personal data such as
names or email addresses; use internal user IDs instead.

## Deletion requests

Requests to delete personal data must be completed within 30 days. They are tracked in the privacy queue and
handled by the data-protection officer together with the owning team.
