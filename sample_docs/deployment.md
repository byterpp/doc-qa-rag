# Deployment Process

## Release schedule

Production deployments happen on Tuesdays and Thursdays between 10:00 and 15:00 CET.
No deployments are allowed on Fridays, on public holidays, or during the code freeze that starts
on December 18 and ends on January 6. Hotfixes for SEV-1 incidents are the only exception to these rules.

## Pipeline stages

Every merge to the main branch triggers the pipeline: lint, unit tests, build of the container image,
integration tests against the staging cluster, and finally a canary release. The canary receives 5% of
production traffic for 30 minutes. If the error rate of the canary is more than 0.5 percentage points above
the stable version, the pipeline rolls back automatically.

## Rollback

To roll back manually, run `kestrel deploy rollback --service <name>`. A rollback restores the previous
container image and configuration in under two minutes. Database migrations are not rolled back automatically;
every migration must ship with a tested down-migration script, reviewed by someone from the platform team.

## Approvals

A production deployment needs one approval from the service owner. Changes touching payments or
authentication additionally need an approval from the security team.
