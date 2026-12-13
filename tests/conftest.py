import shutil
from pathlib import Path

import pytest

from app.config import Settings

SAMPLE_DOCS = Path(__file__).resolve().parents[1] / "data" / "docs"


@pytest.fixture
def settings(tmp_path) -> Settings:
    docs = tmp_path / "docs"
    shutil.copytree(SAMPLE_DOCS, docs)
    return Settings(_env_file=None, llm_provider="extractive", embedding_provider="tfidf",
                    docs_dir=docs, index_dir=tmp_path / "index")
