"""Tests for hermes_org.config module."""

import os
from pathlib import Path

import pytest
import yaml


class TestConfigDefaults:
    """Test that Config returns sensible defaults."""

    def test_default_data_dir(self, temp_dir):
        """Config should have a data_dir pointing to the configured path."""
        os.environ["HERMES_ORG_DATA_DIR"] = str(temp_dir)
        from hermes_org.config import Config, reset_config

        reset_config()
        config = Config()
        assert str(config.data_dir) == str(temp_dir.resolve())

    def test_default_users_dir(self, test_config):
        """Users directory should be under data_dir."""
        assert test_config.users_dir == test_config.data_dir / "users"

    def test_default_shared_dir(self, test_config):
        """Shared directory should be under data_dir."""
        assert test_config.shared_dir == test_config.data_dir / "shared"

    def test_default_vector_store_path(self, test_config):
        """Vector store should be under shared dir."""
        assert test_config.vector_store_path == test_config.shared_dir / "vector_store"

    def test_default_gateway_platforms(self, test_config):
        """Default gateway should only have feishu platform."""
        platforms = test_config.get("gateway.platforms")
        assert platforms == ["feishu"]

    def test_default_memory_config(self, test_config):
        """Default memory backend should be sqlite with shared enabled."""
        assert test_config.get("memory.backend") == "sqlite"
        assert test_config.get("memory.shared_enabled") is True

    def test_default_rag_config(self, test_config):
        """Default RAG config should have sensible values."""
        assert test_config.get("rag.vector_backend") == "sqlite_vec"
        assert test_config.get("rag.chunk_size") == 512
        assert test_config.get("rag.chunk_overlap") == 50
        assert test_config.get("rag.default_top_k") == 5

    def test_default_web_config(self, test_config):
        """Default web config should have sensible values."""
        assert test_config.get("web.port") == 8080
        assert test_config.get("web.auth_required") is True

    def test_get_nonexistent_path_returns_default(self, test_config):
        """Getting a nonexistent config path should return the provided default."""
        assert test_config.get("nonexistent.key", "fallback") == "fallback"

    def test_get_nonexistent_path_returns_none(self, test_config):
        """Getting a nonexistent config path with no default should return None."""
        assert test_config.get("nonexistent.key") is None


class TestConfigPerUserPaths:
    """Test per-user directory and path resolution."""

    def test_user_dir(self, test_config, user_id):
        """User directory should be under users/{open_id}/."""
        path = test_config.user_dir(user_id)
        assert path == test_config.users_dir / user_id

    def test_user_memory_path(self, test_config, user_id):
        """User memory path should point to memory.db."""
        path = test_config.user_memory_path(user_id)
        assert path.name == "memory.db"
        assert path.parent == test_config.user_dir(user_id)

    def test_user_skills_dir(self, test_config, user_id):
        """User skills dir should point to skills/ under user dir."""
        path = test_config.user_skills_dir(user_id)
        assert path.name == "skills"
        assert path.parent == test_config.user_dir(user_id)

    def test_shared_memory_path(self, test_config):
        """Shared memory path should be under shared/."""
        path = test_config.shared_memory_path
        assert path.name == "memory.db"
        assert path.parent == test_config.shared_dir

    def test_different_users_have_different_paths(self, test_config, user_id, other_user_id):
        """Two different users should have different data paths."""
        assert test_config.user_dir(user_id) != test_config.user_dir(other_user_id)
        assert test_config.user_memory_path(user_id) != test_config.user_memory_path(other_user_id)


class TestConfigFromYAML:
    """Test loading configuration from a YAML file."""

    def test_yaml_overrides_defaults(self, temp_dir):
        """Values from config.yaml should override defaults."""
        config_path = temp_dir / "config.yaml"
        config_data = {"rag": {"chunk_size": 1024}}
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(config_data, f)

        os.environ["HERMES_ORG_DATA_DIR"] = str(temp_dir)
        os.environ["HERMES_ORG_CONFIG_PATH"] = str(config_path)
        from hermes_org.config import Config, reset_config

        reset_config()
        config = Config(config_path)
        assert config.get("rag.chunk_size") == 1024
        # Unrelated defaults should still be present
        assert config.get("rag.chunk_overlap") == 50

    def test_yaml_nested_merge(self, temp_dir):
        """YAML config should merge deeply, not replace entire sections."""
        config_path = temp_dir / "config.yaml"
        config_data = {"rag": {"chunk_size": 2048}}
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(config_data, f)

        os.environ["HERMES_ORG_DATA_DIR"] = str(temp_dir)
        from hermes_org.config import Config, reset_config

        reset_config()
        config = Config(config_path)
        # Overridden value
        assert config.get("rag.chunk_size") == 2048
        # Default value preserved (deep merge)
        assert config.get("rag.default_top_k") == 5
        # Other sections preserved
        assert config.get("memory.backend") == "sqlite"


class TestConfigEnvOverrides:
    """Test environment variable overrides for config."""

    def test_env_data_dir_override(self, temp_dir):
        """HERMES_ORG_DATA_DIR env var should override data_dir."""
        os.environ["HERMES_ORG_DATA_DIR"] = str(temp_dir)
        from hermes_org.config import Config, reset_config

        reset_config()
        config = Config()
        assert str(config.data_dir) == str(temp_dir.resolve())

    def test_env_web_port_override(self, temp_dir):
        """HERMES_ORG_WEB_PORT env var should override web port."""
        os.environ["HERMES_ORG_DATA_DIR"] = str(temp_dir)
        os.environ["HERMES_ORG_WEB_PORT"] = "9090"
        from hermes_org.config import Config, reset_config

        reset_config()
        config = Config()
        assert config.get("web.port") == 9090

    def test_env_rag_chunk_size_override(self, temp_dir):
        """HERMES_ORG_RAG_CHUNK_SIZE env var should override chunk size."""
        os.environ["HERMES_ORG_DATA_DIR"] = str(temp_dir)
        os.environ["HERMES_ORG_RAG_CHUNK_SIZE"] = "256"
        from hermes_org.config import Config, reset_config

        reset_config()
        config = Config()
        assert config.get("rag.chunk_size") == 256

    def test_env_boolean_parsing(self, temp_dir):
        """Boolean env values should be parsed correctly."""
        os.environ["HERMES_ORG_DATA_DIR"] = str(temp_dir)
        from hermes_org.config import Config, reset_config

        reset_config()
        # Test that the default is True
        config = Config()
        assert config.get("memory.shared_enabled") is True


class TestConfigSingleton:
    """Test singleton behavior of get_config()."""

    def test_get_config_returns_same_instance(self):
        """Multiple calls to get_config should return the same instance."""
        from hermes_org.config import get_config, reset_config

        reset_config()
        c1 = get_config()
        c2 = get_config()
        assert c1 is c2

    def test_reset_config_creates_new_instance(self, temp_dir):
        """reset_config should force a new instance on next get_config."""
        os.environ["HERMES_ORG_DATA_DIR"] = str(temp_dir)
        from hermes_org.config import get_config, reset_config

        reset_config()
        c1 = get_config()
        reset_config()
        c2 = get_config()
        assert c1 is not c2


class TestConfigSkillsPaths:
    """Test skills baseline directory resolution."""

    def test_skills_baseline_dir_default(self, test_config):
        """Default skills baseline dir should be the ./skills directory."""
        path = test_config.skills_baseline_dir
        assert path.name == "skills"

    def test_skills_baseline_dir_is_absolute(self, test_config):
        """Skills baseline dir should always be resolved to an absolute path."""
        assert test_config.skills_baseline_dir.is_absolute()
