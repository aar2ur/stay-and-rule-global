"""Run the existing development scenarios with the separately frozen Phase 6B policy."""
import json
from pathlib import Path

import rag.grounded as grounded
from rag.grounded_development import run

ROOT = Path(__file__).resolve().parents[1]
grounded.CONFIG = json.loads((ROOT / "rag/generation_config_phase6b.json").read_text(encoding="utf-8"))

if __name__ == "__main__":
    run(ROOT / "reports/rag_phase6b_development.json", cold_reload=False)
