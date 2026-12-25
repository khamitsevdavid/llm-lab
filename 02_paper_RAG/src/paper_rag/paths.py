from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

PAPERS_DIR = ROOT_DIR / "papers"
HTML_DIR = PAPERS_DIR / "html"
MD_DIR = PAPERS_DIR / "md"

CHROMA_DIR = ROOT_DIR / "chroma"

LOGS_DIR = ROOT_DIR / "logs"
LOG_PATH = LOGS_DIR / "diagnostics.log"
