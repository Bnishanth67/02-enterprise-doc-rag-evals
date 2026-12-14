# Enterprise Data Warehouse SLA & Query Governance

## Refresh Schedule & Freshness
Core dimensional models in Snowflake refresh every 15 minutes during business hours (06:00-22:00 EST) and hourly overnight. Finance reconciliation tables finalize by 05:30 EST daily.

## Query Timeouts & Compute Guardrails
Interactive BI dashboard queries on the `BI_WH` warehouse have a hard 45-second timeout. Ad-hoc analytical queries on `ANALYTICS_WH` time out after 300 seconds and must include a `LIMIT` clause when exploring raw event tables.

## Schema & Metric Ownership
Every certified KPI in the semantic layer requires an assigned data owner, a dbt test for uniqueness and non-null keys, and documented SQL logic in the governance catalog.
