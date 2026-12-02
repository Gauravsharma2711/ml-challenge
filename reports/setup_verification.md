# Setup input verification

- Run: 2026-12-02T19:19:04+05:30 → 2026-12-02T19:19:06+05:30
- Data dir source: `env` (folder name `factory_doctor_round1`; absolute path intentionally not recorded)
- Result: **PASS** — required verification errors: 0
- Environment: Python 3.13.5 on Windows-11-10.0.26200-SP0

```
PASS PROBLEM_STATEMENT.md: complete text read (8370 bytes, 8336 chars)
PASS starter_notebook.ipynb: 11 cells; 5 code cells parsed; execution skipped
PASS bearings.csv: (6, 5)
PASS train_machines.csv: (20000, 10)
PASS test_machines.csv: (10000, 9)
PASS sample_submission.csv: (10000, 2); test ID order matches
PASS train_vibration.npy: (20000, 2048), float16; all values scanned
PASS test_vibration.npy: (10000, 2048), float16; all values scanned
Required verification errors: 0
Accuracy: NOT RUN
Macro-F1: NOT RUN
```

## Notes

- Notebook was parsed (JSON + AST), not executed.
- `sample_submission.csv` labels are placeholders, not test ground truth.
- CSV↔NPY pairing is positional per the specification; count checks do not prove semantic alignment.
- Exact-duplicate checks do not prove absence of all leakage.
- Full per-check detail: `reports/setup_verification.json`; checksums: `reports/input_manifest.json`.
