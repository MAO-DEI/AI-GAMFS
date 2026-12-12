# P1-B sparse sampling protocol

Development covers 2023. Divide the year into 26 contiguous, near-equal
strata, then subdivide each stratum into four contiguous, near-equal parts.
Choose one part at random, add a part from the opposite half, then add the
remaining parts. Shuffle eligible dates in each part to fix primary and
backup dates before data inspection.

Validation covers 2024. Divide every month into days 1–15 and days 16–end.
Randomize which half enters first, and select dates and backups independently
of the development RNG. Exclude 2024-07-26 through 2024-08-01 inclusive,
with a configurable guard of seven days on either side. The guard is an
experimental design parameter. Weather dependence can persist across dates.
The default seed is 20261128. The saved sampling.json contains all ordered
candidates. The 2025 test year is reserved.

The cumulative development and validation counts are 26+12, 52+12, 52+24
and 104+24. A confirmed HTTP 404 or 410 can advance to an ordered backup
within the same part. An exhausted part requires investigation. A completed
READY sample retains its chosen date. No ranking uses model or residual
results. Season is descriptive metadata. Sparse sampling may miss rare
events and one year per split limits interannual representativeness.

Archive inputs retain the 54 GEOS-FP model channels at 22:30 UTC and the
12 MERRA-2 reference channels at leads 3 to 24 hours, spaced three hours
apart. Each reference date follows from its UTC valid time. The mapped
time indices are zero-based. The full daily hourly coordinate is verified
before any reference file contributes to READY.

The studies below motivate thinning and sample-size sensitivity experiments.
They do not establish that 26, 52, or 104 samples are sufficient for this
residual experiment.

- [Objective Methods for Thinning the Frequency of Reforecasts while Meeting Postprocessing and Model Validation Needs](https://doi.org/10.1175/WAF-D-21-0162.1)
- [Sensitivity of Calibrated Week-2 Probabilistic Forecast Skill to Reforecast Sampling of the NCEP Global Ensemble Forecast System](https://doi.org/10.1175/WAF-D-15-0166.1)
- [Addressing Challenges Associated with Training Sample Sizes for Effective Calibration of NWP Precipitation Forecasts](https://doi.org/10.1175/MWR-D-23-0159.1)
