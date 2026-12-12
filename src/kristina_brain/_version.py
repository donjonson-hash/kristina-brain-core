"""Единственный рантайм-источник версии пакета (B.5.2).

Истина — pyproject.toml; здесь она читается через importlib.metadata,
чтобы pip list, /healthz, FastAPI и MCP отдавали одну и ту же версию.
"""

import importlib.metadata

try:
    __version__ = importlib.metadata.version("kristina-brain-core")
except importlib.metadata.PackageNotFoundError:  # исходники без установки пакета
    __version__ = "1.14.0"
