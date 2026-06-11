"""Tests for hermes_org.skills.sync — Baseline skill sync with manifest."""

import hashlib
import json
from pathlib import Path

import pytest


def _make_skill_dir(base: Path, name: str, description: str = "") -> Path:
    """Create a minimal skill directory with SKILL.md."""
    skill_dir = base / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"""---
name: {name}
description: {description or f'Skill {name}'}
---
# {name}
""",
        encoding="utf-8",
    )
    return skill_dir


def _hash_dir(d: Path) -> str:
    """Compute MD5 hash of all files in a directory."""
    hasher = hashlib.md5()
    for f in sorted(d.rglob("*")):
        if f.is_file():
            hasher.update(f.read_bytes())
    return hasher.hexdigest()


class TestSkillsSync:
    """Test baseline skill synchronization with manifest."""

    def test_initial_sync_creates_manifest(self, test_config, temp_dir):
        """First sync should copy baseline skills and create manifest."""
        bl_dir = temp_dir / "baseline"
        bl_dir.mkdir()
        _make_skill_dir(bl_dir, "skill-a")
        _make_skill_dir(bl_dir, "skill-b")

        # Target: a clean user skills dir equivalent
        target_dir = temp_dir / "target"
        target_dir.mkdir()

        from hermes_org.skills.sync import SkillsSyncer

        syncer = SkillsSyncer(target_dir=target_dir)
        result = syncer.sync(bl_dir)

        assert result["added"] == 2
        assert result["updated"] == 0
        assert result["skipped"] == 0
        assert (target_dir / "skill-a" / "SKILL.md").exists()
        assert (target_dir / "skill-b" / "SKILL.md").exists()

    def test_sync_skips_unchanged(self, test_config, temp_dir):
        """Should not overwrite skills that haven't changed in baseline."""
        bl_dir = temp_dir / "baseline"
        bl_dir.mkdir()
        _make_skill_dir(bl_dir, "skill-a")

        target_dir = temp_dir / "target"
        target_dir.mkdir()

        from hermes_org.skills.sync import SkillsSyncer

        syncer = SkillsSyncer(target_dir=target_dir)

        # First sync
        result1 = syncer.sync(bl_dir)
        assert result1["added"] == 1

        # Second sync with unchanged baseline
        result2 = syncer.sync(bl_dir)
        assert result2["added"] == 0
        assert result2["updated"] == 0
        assert result2["skipped"] >= 1

    def test_sync_updates_when_baseline_changes(self, test_config, temp_dir):
        """Should update skills whose baseline version changed."""
        bl_dir = temp_dir / "baseline"
        bl_dir.mkdir()
        _make_skill_dir(bl_dir, "skill-a", "Version 1")

        target_dir = temp_dir / "target"
        target_dir.mkdir()

        from hermes_org.skills.sync import SkillsSyncer

        syncer = SkillsSyncer(target_dir=target_dir)

        # First sync
        syncer.sync(bl_dir)

        # Modify baseline
        (bl_dir / "skill-a" / "SKILL.md").write_text(
            "---\nname: skill-a\ndescription: Version 2\n---\n# Updated\n",
            encoding="utf-8",
        )

        # Second sync should update
        result2 = syncer.sync(bl_dir)
        assert result2["updated"] >= 1

    def test_sync_skips_user_modified(self, test_config, temp_dir):
        """Should NOT overwrite skills the user has modified."""
        bl_dir = temp_dir / "baseline"
        bl_dir.mkdir()
        _make_skill_dir(bl_dir, "skill-a", "Baseline version")

        target_dir = temp_dir / "target"
        target_dir.mkdir()

        from hermes_org.skills.sync import SkillsSyncer

        syncer = SkillsSyncer(target_dir=target_dir)

        # First sync
        syncer.sync(bl_dir)

        # User modifies the skill
        (target_dir / "skill-a" / "SKILL.md").write_text(
            "---\nname: skill-a\ndescription: My custom version\n---\n# Custom\n",
            encoding="utf-8",
        )

        # Baseline also changes
        (bl_dir / "skill-a" / "SKILL.md").write_text(
            "---\nname: skill-a\ndescription: New baseline version\n---\n# New Baseline\n",
            encoding="utf-8",
        )

        # Sync should skip because user has a different hash than the sync record
        result2 = syncer.sync(bl_dir)
        assert result2["skipped"] >= 1
        # User version should be preserved
        content = (target_dir / "skill-a" / "SKILL.md").read_text(encoding="utf-8")
        assert "My custom version" in content

    def test_sync_removes_stale_manifest_entries(self, test_config, temp_dir):
        """Manifest entries for removed baseline skills should be cleaned."""
        bl_dir = temp_dir / "baseline"
        bl_dir.mkdir()
        _make_skill_dir(bl_dir, "skill-a")

        target_dir = temp_dir / "target"
        target_dir.mkdir()

        from hermes_org.skills.sync import SkillsSyncer

        syncer = SkillsSyncer(target_dir=target_dir)
        syncer.sync(bl_dir)

        # Remove skill from baseline
        import shutil
        shutil.rmtree(bl_dir / "skill-a")

        # Resync — the manifest entry should be cleaned
        # Create a new baseline so sync has something to do
        _make_skill_dir(bl_dir, "skill-b")

        result2 = syncer.sync(bl_dir)
        manifest = syncer._read_manifest()

        # skill-a should no longer be in manifest (removed from baseline)
        # but it was already synced to target and not removed from target
        assert "skill-a" not in manifest
