"""Configuration management for hermes-org.

Loads configuration from:
1. Environment variables (highest priority)
2. config.yaml file
3. Defaults (lowest priority)
"""

import os
import logging
from pathlib import Path
from typing import Any, Optional

import yaml

logger = logging.getLogger(__name__)

# Default data directory (relative to project root, or absolute)
DEFAULT_DATA_DIR = Path(os.getenv("HERMES_ORG_DATA_DIR", "./data"))

# Default config path
DEFAULT_CONFIG_PATH = Path(os.getenv("HERMES_ORG_CONFIG_PATH", "./config.yaml"))


def _load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load configuration from a YAML file. Returns empty dict if file doesn't exist."""
    if not config_path.exists():
        logger.debug("No config file found at %s, using defaults", config_path)
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve_path(raw: str | Path, base_dir: Path) -> Path:
    """Resolve a path, expanding ~ and making relative paths absolute."""
    path = Path(str(raw))
    if str(path).startswith("~"):
        path = path.expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


class Config:
    """Centralized configuration for hermes-org.

    Supports nested key access via dot notation (e.g., "rag.top_k").
    """

    def __init__(self, config_path: Optional[Path] = None):
        self._config_path = config_path or DEFAULT_CONFIG_PATH
        self._project_root = Path(__file__).parent.parent.resolve()

        # Load layers: defaults → yaml → env
        self._data: dict[str, Any] = self._defaults()
        yaml_data = _load_yaml_config(self._config_path)
        self._merge(self._data, yaml_data)
        # Env vars override YAML (simple key mapping for common settings)
        self._apply_env_overrides()

    @staticmethod
    def _defaults() -> dict[str, Any]:
        return {
            "data_dir": str(DEFAULT_DATA_DIR),
            "gateway": {
                "platforms": ["feishu"],
            },
            "memory": {
                "backend": "sqlite",
                "shared_enabled": True,
            },
            "skills": {
                "baseline_dir": "./skills",
            },
            "rag": {
                "vector_backend": "sqlite_vec",
                "chunk_size": 512,
                "chunk_overlap": 50,
                "default_top_k": 5,
            },
            "web": {
                "port": 8080,
                "auth_required": True,
                "admin_password": "admin",
            },
        }

    def _merge(self, base: dict, override: dict) -> None:
        """Recursively merge override into base."""
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._merge(base[key], value)
            else:
                base[key] = value

    def _apply_env_overrides(self) -> None:
        """Apply environment variable overrides for common settings."""
        env_map = {
            "HERMES_ORG_DATA_DIR": "data_dir",
            "HERMES_ORG_WEB_PORT": "web.port",
            "HERMES_ORG_WEB_ADMIN_PASSWORD": "web.admin_password",
            "HERMES_ORG_RAG_CHUNK_SIZE": "rag.chunk_size",
            "HERMES_ORG_RAG_DEFAULT_TOP_K": "rag.default_top_k",
            "FEISHU_APP_ID": "feishu.app_id",
            "FEISHU_APP_SECRET": "feishu.app_secret",
            "FEISHU_VERIFICATION_TOKEN": "feishu.verification_token",
        }
        for env_key, config_path in env_map.items():
            value = os.getenv(env_key)
            if value is not None:
                self._set_nested(config_path, value)

    def _set_nested(self, path: str, value: str) -> None:
        """Set a nested config value by dot-separated path, auto-converting types."""
        keys = path.split(".")
        target = self._data
        for key in keys[:-1]:
            if key not in target:
                target[key] = {}
            target = target[key]
        # Auto-convert types
        key = keys[-1]
        if value.isdigit():
            target[key] = int(value)
        elif value.lower() in ("true", "false"):
            target[key] = value.lower() == "true"
        else:
            target[key] = value

    def get(self, path: str, default: Any = None) -> Any:
        """Get a config value by dot-separated path.

        Examples:
            config.get("rag.top_k")
            config.get("memory.shared_enabled")
        """
        keys = path.split(".")
        node = self._data
        for key in keys:
            if isinstance(node, dict) and key in node:
                node = node[key]
            else:
                return default
        return node

    @property
    def data_dir(self) -> Path:
        return _resolve_path(self._data["data_dir"], self._project_root)

    @property
    def users_dir(self) -> Path:
        return self.data_dir / "users"

    @property
    def shared_dir(self) -> Path:
        return self.data_dir / "shared"

    @property
    def skills_baseline_dir(self) -> Path:
        raw = self._data["skills"]["baseline_dir"]
        return _resolve_path(raw, self._project_root)

    def user_dir(self, user_id: str) -> Path:
        """Get the data directory for a specific user."""
        return self.users_dir / user_id

    def user_memory_path(self, user_id: str) -> Path:
        """Get the path to a user's memory SQLite database."""
        return self.user_dir(user_id) / "memory.db"

    def user_skills_dir(self, user_id: str) -> Path:
        """Get the path to a user's personal skills directory."""
        return self.user_dir(user_id) / "skills"

    @property
    def shared_memory_path(self) -> Path:
        """Get the path to the shared team memory database."""
        return self.shared_dir / "memory.db"

    @property
    def vector_store_path(self) -> Path:
        """Get the path to the vector store directory."""
        return self.shared_dir / "vector_store"


# Singleton config instance
_config_instance: Optional[Config] = None


def get_config(config_path: Optional[Path] = None) -> Config:
    """Get the singleton Config instance, creating it if needed."""
    global _config_instance
    if _config_instance is None:
        _config_instance = Config(config_path)
    return _config_instance


def reset_config() -> None:
    """Reset the singleton config instance (useful for testing)."""
    global _config_instance
    _config_instance = None
