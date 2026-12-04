# Dashboard UI implementation

Spec: `../specs/2026-12-04-dashboard-design.md`

## Task 1: Apply the approved layout and live preview readings

1. Add a regression check for preview data sources, missing/error data, retained-value age, delayed responses and connection loss. Verify it fails before implementation.
2. Rearrange `index.html` and update responsive CSS. Preserve control IDs and existing backend routes.
3. Display preview readings through `/api/status`; remove duplicate numeric OpenCV labels while retaining mirrored face/ROI geometry and recording indicator. Remove frontend algorithm selector; POS remains the waveform default.
4. Run Node UI checks, Python backend tests and headless desktop/mobile rendering with deterministic API fixtures. No physical device operation is required for this UI change.
5. Review the diff independently, fix material findings, commit on dev and push without rewriting history. Confirm remote SHA.

Expected: existing controls still work; only right-side badges 1/2; green frame includes both reference devices and pleth waveform; no stale or wrong-source preview readings.

## Review focus

Check template IDs and handlers, real status payload compatibility, disabled/stale readings, calibrated BP semantics, recorded-video behavior and layout at narrow widths. Do not change model inference or pull temporary demo-package behavior into dev.

## Execution notes

- Base: cb5a0001589fe13f1246d4385d40237424b9c669. Working tree clean before editing.
- Ruling: edit the existing dev checkout as explicitly requested; no additional worktree or dependency installation is needed.
- The shell-based skill ledger helpers are replaced by this compact record on Windows; validation evidence is recorded below.
- Final review: a slow status response must still update recording and connection controls. Fixed by rejecting globally out-of-order responses separately from the preview's three-second freshness check; regression test observed RED then GREEN.
- Validation: Python suite 197 passed and one opt-in pretrained CPU inference skipped; existing Node UI checks, preview source/timeout checks and headless desktop/mobile browser checks passed. No physical devices were opened during this UI validation.
