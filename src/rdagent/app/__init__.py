"""The demonstration application: a thin service layer over the frozen runs and the existing engine.

    python -m rdagent.app                 # demo mode: recorded answers, no credentials, http://127.0.0.1:8765

- recorded.py  answers, traces and metrics read from the frozen phase 4 runs (results/frozen/)
- review.py    the blind human-review datasets and the separately stored human labels
- service.py   everything the pages show, as plain dicts; no web framework
- server.py    a standard-library HTTP server and the static pages in static/

It adds no dependency. Demo mode never calls a model. Live mode (configurations A and E on new
questions) is opt-in, loopback-only, and spends against a small local cap; see docs/DEMO.md.
"""
