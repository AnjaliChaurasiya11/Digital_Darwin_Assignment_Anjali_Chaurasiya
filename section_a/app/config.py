import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    database: Path
    documents: Path
    base_url: str
    api_key: str
    model: str

    @classmethod
    def load(cls) -> "Settings":
        load_dotenv(ROOT / ".env")
        return cls(
            Path(os.getenv("DATA_DB") or ROOT / "data" / "saathi_mart.db").resolve(),
            Path(os.getenv("DOCS_DIR") or ROOT / "data" / "docs").resolve(),
            (os.getenv("LLM_BASE_URL") or "http://127.0.0.1:11434/v1").rstrip("/"),
            os.getenv("LLM_API_KEY") or "",
            os.getenv("LLM_MODEL") or "",
        )
