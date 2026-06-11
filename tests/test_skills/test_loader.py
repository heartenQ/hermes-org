"""Tests for hermes_org.skills.loader — Three-layer skill loading."""

import tempfile
from pathlib import Path

import pytest


# ── Helpers ─────────────────────────────────────────────────────────────

def _make_skill_dir(base: Path, name: str, description: str = "") -> Path:
    """Create a minimal skill directory with SKILL.md."""
    skill_dir = base / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    content = f"""---
name: {name}
description: {description or f'Skill {name}'}
---
# {name}

This is the {name} skill.
"""
    (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")
    return skill_dir


# ── Tests ───────────────────────────────────────────────────────────────


class TestSkillLoaderLayers:
    """Test three-layer skill loading priority."""

    def test_loads_baseline_skills(self, test_config, user_id, temp_dir):
        """Should load skills from the baseline directory."""
        baseline_dir = temp_dir / "baseline"
        baseline_dir.mkdir()
        _make_skill_dir(baseline_dir, "baseline-skill", "A baseline skill")

        from hermes_org.skills.loader import SkillLoader

        loader = SkillLoader(test_config)
        skills = loader._scan_directory(baseline_dir)
        assert "baseline-skill" in skills
        assert skills["baseline-skill"].description == "A baseline skill"

    def test_loads_user_skills(self, test_config, user_id, temp_dir):
        """Should load skills from the user's personal directory."""
        user_dir = test_config.user_skills_dir(user_id)
        user_dir.mkdir(parents=True, exist_ok=True)
        _make_skill_dir(user_dir, "my-skill", "My personal skill")

        from hermes_org.skills.loader import SkillLoader

        loader = SkillLoader(test_config)
        skills = loader._scan_directory(user_dir)
        assert "my-skill" in skills
        assert skills["my-skill"].description == "My personal skill"

    def test_user_overrides_baseline(self, test_config, user_id, temp_dir):
        """User skill with same name should override baseline."""
        baseline_dir = temp_dir / "baseline"
        baseline_dir.mkdir()
        _make_skill_dir(baseline_dir, "shared-skill", "Baseline version")

        user_dir = test_config.user_skills_dir(user_id)
        user_dir.mkdir(parents=True, exist_ok=True)
        _make_skill_dir(user_dir, "shared-skill", "My custom version")

        from hermes_org.skills.loader import SkillLoader

        loader = SkillLoader(test_config)
        skills = loader.load_skills(user_id, baseline_dir=baseline_dir)
        assert skills["shared-skill"].description == "My custom version"

    def test_baseline_overrides_hermes_builtin(self, test_config, temp_dir):
        """Baseline skill should override hermes builtin with same name."""
        # Note: This test verifies the merge order without actual hermes builtins
        baseline_dir = temp_dir / "baseline"
        baseline_dir.mkdir()
        _make_skill_dir(baseline_dir, "override-skill", "Baseline override")

        # Simulate hermes builtin skill with same name
        hermes_skills = {"override-skill": type("Skill", (), {"name": "override-skill", "description": "Builtin version"})()}

        from hermes_org.skills.loader import SkillLoader

        loader = SkillLoader(test_config)
        result = loader._merge_layers(
            hermes_builtin=hermes_skills,
            baseline=loader._scan_directory(baseline_dir),
            user={},
        )
        assert result["override-skill"].description == "Baseline override"


class TestSkillLoaderEdgeCases:
    """Test edge cases for skill loading."""

    def test_missing_user_dir_is_graceful(self, test_config, user_id, temp_dir):
        """If user skills dir doesn't exist, should not raise error."""
        baseline_dir = temp_dir / "baseline"
        baseline_dir.mkdir()
        _make_skill_dir(baseline_dir, "test-skill")

        from hermes_org.skills.loader import SkillLoader

        loader = SkillLoader(test_config)
        skills = loader.load_skills(
            user_id,
            baseline_dir=baseline_dir,
            hermes_builtin_dir=None,  # no builtins
        )
        assert "test-skill" in skills

    def test_empty_baseline_dir(self, test_config, user_id, temp_dir):
        """Empty baseline dir should return empty skills."""
        baseline_dir = temp_dir / "baseline_empty"
        baseline_dir.mkdir()

        from hermes_org.skills.loader import SkillLoader

        loader = SkillLoader(test_config)
        skills = loader._scan_directory(baseline_dir)
        assert skills == {}

    def test_dir_with_no_skill_md_is_skipped(self, temp_dir):
        """Directories without SKILL.md should be ignored."""
        (temp_dir / "not-a-skill").mkdir()
        (temp_dir / "not-a-skill" / "README.md").write_text("not a skill")

        from hermes_org.skills.loader import SkillLoader

        config = type("Config", (), {})()
        loader = SkillLoader(config)
        skills = loader._scan_directory(temp_dir)
        assert "not-a-skill" not in skills

    def test_loads_recursive_skills(self, test_config, temp_dir):
        """Should find skills in nested directories (category folders)."""
        baseline_dir = temp_dir / "baseline"
        baseline_dir.mkdir()
        # Create nested skills — use just the leaf name in frontmatter
        (baseline_dir / "devops" / "deploy").mkdir(parents=True)
        (baseline_dir / "devops" / "deploy" / "SKILL.md").write_text(
            "---\nname: deploy\ndescription: Deployment skill\n---\n# Deploy\n",
            encoding="utf-8",
        )
        (baseline_dir / "devops" / "monitor").mkdir(parents=True)
        (baseline_dir / "devops" / "monitor" / "SKILL.md").write_text(
            "---\nname: monitor\ndescription: Monitoring skill\n---\n# Monitor\n",
            encoding="utf-8",
        )

        from hermes_org.skills.loader import SkillLoader

        loader = SkillLoader(test_config)
        skills = loader._scan_directory(baseline_dir)
        assert "deploy" in skills
        assert "monitor" in skills


class TestSkillLoaderParsing:
    """Test SKILL.md parsing."""

    def test_parses_frontmatter(self, temp_dir):
        """Should parse YAML frontmatter from SKILL.md."""
        skill_dir = _make_skill_dir(temp_dir, "test-skill", "Test description")

        from hermes_org.skills.loader import SkillLoader

        config = type("Config", (), {})()
        loader = SkillLoader(config)
        skill = loader._parse_skill(skill_dir)
        assert skill is not None
        assert skill.name == "test-skill"
        assert skill.description == "Test description"

    def test_parses_version(self, temp_dir):
        """Should parse optional version field."""
        skill_dir = temp_dir / "versioned-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            """---
name: versioned-skill
description: With version
version: 2.0.0
---
# Content
""",
            encoding="utf-8",
        )

        from hermes_org.skills.loader import SkillLoader

        config = type("Config", (), {})()
        loader = SkillLoader(config)
        skill = loader._parse_skill(skill_dir)
        assert skill.metadata.get("version") == "2.0.0"

    def test_no_name_in_frontmatter_uses_dirname(self, temp_dir):
        """If frontmatter has no name, should fall back to directory name."""
        skill_dir = temp_dir / "unnamed-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            """---
description: No name field
---
# Content
""",
            encoding="utf-8",
        )

        from hermes_org.skills.loader import SkillLoader

        config = type("Config", (), {})()
        loader = SkillLoader(config)
        skill = loader._parse_skill(skill_dir)
        assert skill.name == "unnamed-skill"

    def test_no_frontmatter_is_graceful(self, temp_dir):
        """SKILL.md without frontmatter should still load."""
        skill_dir = temp_dir / "plain-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            """# Plain Skill

Just content, no frontmatter.
""",
            encoding="utf-8",
        )

        from hermes_org.skills.loader import SkillLoader

        config = type("Config", (), {})()
        loader = SkillLoader(config)
        skill = loader._parse_skill(skill_dir)
        assert skill is not None
        assert skill.name == "plain-skill"
