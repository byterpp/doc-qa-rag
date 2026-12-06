# Code Review Guidelines

## Pull request size

Keep pull requests under 400 changed lines, excluding generated files and lockfiles. Larger changes should be
split into a stack of smaller pull requests or hidden behind a feature flag.

## Review expectations

Reviewers should give a first response within one working day. Every pull request needs at least one approval;
changes to shared libraries in the `core/` directory need two approvals, one of them from a code owner.

## What reviewers check

Correctness and tests come first, then readability, then performance. Style issues that the linter can catch
should not be raised in review: fix the linter configuration instead. Prefix optional suggestions with "nit:"
so the author knows they are not blocking.

## Merging

The author merges their own pull request after approval, using squash merge. The commit message must reference
the ticket ID, for example `KST-1234: add retry to telemetry upload`.
