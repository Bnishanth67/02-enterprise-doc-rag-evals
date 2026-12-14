# PII Handling & Data Compliance Policy

## Restricted Identifiers
Social Security Numbers, payment card PANs, and raw bank routing numbers are classified as Restricted PII. They must never be logged in application stdout, stored in analytics marts, or sent to external LLM APIs.

## Retention & Deletion
Customer support transcripts are masked after 90 days and purged after 3 years unless a legal hold is active. Access to unmasked staging tables requires quarterly IAM approval.
