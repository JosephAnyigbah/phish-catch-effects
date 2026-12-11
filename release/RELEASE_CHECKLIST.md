# Release checklist (tag v1.0-results)

- [x] Every table in the manuscript comes from a file in 05_results/tables (no typed numbers)
- [x] Group cells with fewer than 10 treated staff merged or marked; all displayed T3 subgroup cells have at least 28 treated staff. Step 03's small-cell warning is the missing-role level (0 treated), excluded from the planned subgroup table.
- [x] 01_audit/replication_log.md filled from T1_replication.csv
- [x] 01_audit/deviations.md records the post-freeze DATA_MODE switch
- [x] release/SHA256SUMS.txt written by tools/make_release.py
- [x] No raw or clean data, no REHEARSAL_ files, no keys in the release commit
- [x] Open data cited (CC BY 4.0) and never copied into the repository
- [x] README table map checked against the output files
- [ ] Tag v1.0-results pushed. Archive DOI (Zenodo) at acceptance
