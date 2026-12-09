import sys
from pathlib import Path

# permite "from app import app" ejecutando pytest desde servicio/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
