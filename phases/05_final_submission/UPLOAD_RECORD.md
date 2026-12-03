# Leaderboard upload record

Fill this in **only with what was actually observed** after each manual upload. Unknown values stay `PENDING`.

**Upload window and limits** (from PROBLEM_STATEMENT.md, not checked live): 3 December 2026 10:00 AM IST to 5 December 2026 10:00 AM IST; 5 uploads per day, resetting at midnight IST.

**Scoring:** the public leaderboard uses 30% of the test set. Final ranking uses the private 70%, based on the team's best public upload.

## Validated file

| Field | Value |
|---|---|
| File | `submissions/factory_doctor_final-p3-002.csv` |
| SHA-256 | `3902c1c72853b922f71a4aae00aaa50049b6b2e17539de7ff014ee71cb386585` |
| Pipeline | `configs/final_pipeline.json` (p3-002 single model, argmax, refitted on 20,000 rows) |
| Local validation | PASS (`reports/phase05/submission_validation.json`; `scripts/validate_submission.py`) |

Before uploading, check that the file is unchanged:

```powershell
(Get-FileHash submissions\factory_doctor_final-p3-002.csv -Algorithm SHA256).Hash
```

The result must equal the SHA-256 above (PowerShell prints it in upper case).

## Uploads

| # | File | SHA-256 | Upload time (IST) | Uploaded by | Accepted? | Public score | Notes |
|---|---|---|---|---|---|---|---|
| 1 | factory_doctor_final-p3-002.csv | 3902c1c7…b386585 | PENDING | PENDING | PENDING | PENDING | |

**Improvement cycle 1 (2026-12-03):** the round 3 review found no promotable candidate, so **no new submission was created**. The validated file above remains the release file. A user-reported public score of 0.9733 exists; upload #1 stays PENDING until the owner records what was actually observed.

**Private leaderboard score:** UNKNOWN (published by the organizer after the competition).
