# Camera respiration integration implementation plan

**Goal:** Add a labeled camera-derived breathing-rate baseline to `dev` and retain the existing platform functions.

**Architecture:** `webapp/respiration.py` owns source-branch signal estimation and the 32-second live buffer. `Engine` feeds the same face RGB and monotonic timestamps used for rPPG and exposes the result via `/api/status`. The existing dashboard renders it separately from BCG.

**Tech stack:** Python, NumPy, SciPy, Flask, existing browser JavaScript; no new default dependencies.

**Spec:** `docs/superpowers/specs/2026-12-01-camera-respiration-design.md`.

## Global constraints

- Keep the POS/CHROM, BCG, blood pressure, blood oxygen, recording and Windows launcher behavior.
- Do not claim the baseline is either neural route or medically validated.
- Avoid extrapolating across timestamps or retaining stale output on signal loss.
- The missing neural checkpoints must not be fabricated.

## Tasks

1. Add failing tests for 15 breaths/minute amplitude modulation, invalid/short inputs, 32 seconds of live RGB, timestamp gaps, reset and inference-off behavior. Port the branch estimator and implement the live buffer; rerun tests.
2. Add failing tests for `/api/status`, reset and browser display. Connect the estimator to the engine and add a separate camera respiration card; rerun tests.
3. Preserve applicable source branch functionality as available, document model and weight limitations, run the full existing test suite and exercise the actual camera without writing a recording.
4. Review the final diff, verify the GitHub branch has not advanced, and fast-forward the verified result to `dev`.
