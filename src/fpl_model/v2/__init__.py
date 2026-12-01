"""The v2 projection model.

Built from raw match data, every piece scored walk-forward before it ships:

- team strength: a ridge Poisson GLM on team-match xG, calibrated, optionally
  blended with bookmaker odds (`team_model`, `odds`)
- player threat: on-pitch share of team xG / xA, shrunk to the position (`project`)
- minutes: logistic start / sub-appearance models (`minutes`) and per-fixture
  availability from the injury news (`availability`)
- the FPL scoring rules applied exactly (`scoring`)

`engine.build` wraps it in the `Pipeline` contract the CLI, web UI and
explainer already consume, via `adapter`.
"""
