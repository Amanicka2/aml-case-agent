"""Settings for the agent, all overridable with environment variables.

This project builds on the aml-detector project (the XGBoost model, its features
and the DuckDB database), so the main setting is where that project lives.
"""
import os
from pathlib import Path

# Where the aml-detector project lives. Default: the folder layout on Arjun's Mac.
AML_DETECTOR_DIR = Path(os.environ.get(
    "AML_DETECTOR_DIR",
    Path(__file__).resolve().parents[3] / "money laundering detection" / "aml-gnn",
))

DB_PATH = Path(os.environ.get("AML_DB", AML_DETECTOR_DIR / "data" / "aml.duckdb"))
PATTERNS_PATH = Path(os.environ.get("AML_PATTERNS", AML_DETECTOR_DIR / "data" / "HI-Small_Patterns.txt"))

# Local LLM server (Ollama runs on this address by default).
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("AGENT_MODEL", "qwen3:8b")

# How far back the investigation tools look, and how many rows they return.
HISTORY_WINDOW_DAYS = 7
MAX_ROWS = 15
