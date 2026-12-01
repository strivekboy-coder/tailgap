# Command and file conventions

Use the `tailgap` Python namespace or `tailgap` CLI for new work.

```bash
tailgap audit --audit-table data/audit.csv --protocol configs/tailgap/default.yaml --output-dir outputs/audit
tailgap compare --help
```

Project protocols live in `configs/tailgap/`. Use the protocol files and
output tables produced by the same source version. This release uses updated
names for protocol identities, result schemas and some fields and filenames.
Create replacement audit tables and summaries from the existing evaluation
inputs before combining results from different versions.
