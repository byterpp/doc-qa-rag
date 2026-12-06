# On-call and Incident Response

## Rotation

Each engineering team runs a weekly on-call rotation that starts on Monday at 09:00. Engineers join the rotation
after their third month at the company. The on-call engineer receives an allowance of 400 PLN per week,
plus 150 PLN for every page that arrives between 22:00 and 07:00.

## Severity levels

SEV-1: the product is down or customer data is at risk. Acknowledge within 5 minutes, all hands.
SEV-2: a major feature is broken for many customers. Acknowledge within 15 minutes.
SEV-3: a minor problem with a workaround. Handled during working hours.

## During an incident

The first responder becomes the incident commander until they hand the role over explicitly. The incident
commander opens a channel named `#inc-<date>-<short-name>`, posts updates every 30 minutes for SEV-1
and every hour for SEV-2, and decides when the incident is resolved.

## Postmortems

Every SEV-1 and SEV-2 incident needs a blameless postmortem, published within 5 working days.
The postmortem lists the timeline, root cause, impact and action items, each with an owner and a due date.
