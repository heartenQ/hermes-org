"""Global test fixtures for hermes-org."""

import os
import shutil
import tempfile
from pathlib import Path

import pytest

# Ensure hermes-org source is on the path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test data. Cleaned up after the test."""
    tmp = tempfile.mkdtemp(prefix="hermes_org_test_")
    yield Path(tmp)
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture
def test_config(temp_dir):
    """Create a Config instance pointing to a temporary data directory.

    Sets HERMES_ORG_DATA_DIR so the config singleton uses the temp dir.
    Resets the singleton after the test.
    """
    old_env = os.environ.get("HERMES_ORG_DATA_DIR")
    os.environ["HERMES_ORG_DATA_DIR"] = str(temp_dir)

    # Reset singleton so it picks up the new env var
    from hermes_org.config import reset_config, get_config

    reset_config()
    config = get_config()

    # Create required directories
    config.users_dir.mkdir(parents=True, exist_ok=True)
    config.shared_dir.mkdir(parents=True, exist_ok=True)
    config.vector_store_path.mkdir(parents=True, exist_ok=True)

    yield config

    # Cleanup
    reset_config()
    if old_env is not None:
        os.environ["HERMES_ORG_DATA_DIR"] = old_env
    else:
        os.environ.pop("HERMES_ORG_DATA_DIR", None)


@pytest.fixture
def user_id():
    """Sample Feishu open_id for testing."""
    return "ou_test_user_001"


@pytest.fixture
def other_user_id():
    """Another sample Feishu open_id for cross-user testing."""
    return "ou_test_user_002"


@pytest.fixture
def admin_user_id():
    """Sample admin user's Feishu open_id."""
    return "ou_admin_001"


@pytest.fixture
def sample_config_yaml(temp_dir):
    """Create a sample config.yaml file for testing."""
    import yaml

    config_data = {
        "data_dir": str(temp_dir),
        "memory": {"shared_enabled": True},
        "rag": {"chunk_size": 256, "default_top_k": 3},
        "web": {"port": 0, "auth_required": False},
    }
    config_path = temp_dir / "config.yaml"
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(config_data, f)
    return config_path
