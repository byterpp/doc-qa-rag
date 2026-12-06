# Architecture Overview

## Services

The platform consists of three groups of services: fleet management (robot registration, configuration, firmware
updates), telemetry (ingestion and storage of sensor data) and the customer dashboard. Services communicate
over gRPC inside the cluster; only the dashboard API is exposed publicly, through the API gateway.

## Data stores

PostgreSQL is the primary database for transactional data. Telemetry is ingested through Kafka and stored in
ClickHouse. Firmware images are stored in object storage and distributed to robots through a CDN.

## Firmware updates

Firmware updates are rolled out in waves: first to the internal test fleet, then to 10% of customer robots,
then to everyone. Each wave waits at least 48 hours. A robot that fails to boot new firmware falls back to the
previous version automatically.

## Languages

Backend services are written in Go, data pipelines in Python, and the dashboard in TypeScript with React.
Robot-side software is written in C++.
