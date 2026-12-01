# Camera respiration integration

Integrate the `Respiratory-Rate` branch into the existing `dev` web platform without changing the BCG device reading, video vitals, recording or one-click startup. Show video-derived respiration separately from BCG respiration.

The source branch supplies two experimental neural routes and an amplitude-modulation baseline. The neural routes require two locally trained checkpoints that are not in GitHub and were not found locally. The user has requested continuing without them. Preserve this distinction and never substitute a baseline value for a neural prediction.

Use the branch's pulse-amplitude modulation algorithm and respiratory spectral estimator as an explicitly labeled research baseline. Reuse the existing POS facial RGB samples with their timestamps, resample to 30 Hz, collect 32 seconds of continuous data and estimate every 5 seconds. Clear the result on signal loss, disabled inference, reset or camera stop. This adapts the source baseline from its offline RhythmFormer signal to the live POS signal; its clinical accuracy and cross-device equivalence are not established.

Alternatives considered: the original neural routes cannot produce valid predictions without their checkpoints; using BCG alone would not integrate camera respiration. Keep the source model integration independently available if its files can be obtained, and expose missing weights rather than generating values from uninitialized models.
