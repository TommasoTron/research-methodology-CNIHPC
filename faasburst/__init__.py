"""faasburst: pipeline for studying non-Poisson burstiness in FaaS scheduling."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "engine" / "build" / "faassim"
