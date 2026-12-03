# Contributing to legwork

Thanks for your interest in contributing!

## Development Setup

Python 3.11+ and Node.js (for JS-model parity tests in `tests/test_jsmodel.py`) are required for the full test suite:

```bash
pip install -e ".[dev]"
python -m pytest tests -q
```

## Guidelines

- **Keep the engine race-agnostic.** Never hardcode race-specific names, dates, coordinates, or historical facts inside `legwork_ultra/`. Push race specifics into `race.toml`, CLI flags, or CSV inputs.
- **No external network calls at runtime.** Forecasts and model cross-checks are read from saved local files, and generated HTML reports must work completely offline.
- **Preserve the single-solver invariant.** Objective prices and branch-and-bound search stay in `legwork_ultra/nutrition.py`; browser JS only sums pre-solved unit counts.
- **Test invariants, not just happy paths.** All tests use generated synthetic fixtures in `tests/synth.py` so the suite runs anywhere without third-party GPX or results files.

## Out of Scope

- Live map tile fetching, weather API polling, or GPS watch FIT/TCX export.
- Multi-night sleep modelling or sweat-rate prescription.
- Kit recommendations (the tool weighs a user-supplied kit list; it does not advise on mandatory gear).
