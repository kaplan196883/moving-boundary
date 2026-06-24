"""Load API keys into os.environ for the experiment harness.

Looks for a local `.env` file in this directory (lines of the form KEY=value);
keys already set in the environment take precedence. NO key material ships with
this supplement. Set your own before running run_experiment.py, e.g. in ./.env:

    OPENAI_API_KEY=...
    ANTHROPIC_API_KEY=...
    TOGETHER_API_KEY=...
    MINIMAX_API_KEY=...
"""
import os
from pathlib import Path

_ENV = Path(__file__).resolve().parent / ".env"
if _ENV.exists():
    for line in _ENV.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v and not os.environ.get(k):
            os.environ[k] = v
