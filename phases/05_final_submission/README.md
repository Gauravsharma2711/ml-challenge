# Phase 5: Final Confirmation, Full-Data Training & Submission

**Implementation status:** COMPLETE (2026-12-02).

**Git publishing:** PENDING. **Leaderboard upload:** PENDING.

**Objective:** Run the frozen Phase 4 pipeline once on the untouched confirmation holdout, refit it on all 20,000 training rows, and produce a validated submission.

| Document | Content |
|---|---|
| `FINAL_REPORT.md` | Pipeline, development and confirmation results, final fit, submission, verification, reproduction, limitations |
| `UPLOAD_RECORD.md` | Validated file, checksum and upload log template (values PENDING until observed) |

**Result:**

- **Confirmation (one-time, 4,000 rows):** macro-F1 **0.9670**, Accuracy **0.9645**
- **Development OOF:** 0.9631 / 0.9603
- **Submission:** `submissions/factory_doctor_final-p3-002.csv`, SHA-256 `3902c1c7…b386585`

**Exit criteria:**

- [x] Frozen pipeline confirmation evaluated once and reported honestly
- [x] Final fit on all 20,000 training rows under the frozen recipe
- [x] Saved model reproduces test predictions in a fresh process (byte-identical submission)
- [x] Submission passes every format and id check
- [x] Raw inputs and split unchanged
- [x] Report, log and handoff updated
- [ ] Git commit and push: owner (manual)
- [ ] Leaderboard upload: owner (manual)
