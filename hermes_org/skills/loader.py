"""Three-layer skill loader.

Load priority (highest → lowest):
  1. User personal skills  — data/users/{open_id}/skills/
  2. Baseline skills       — hermes_org/skills/ (shipped with package)
  3. Hermes builtin skills — hermes/skills/ (library dependency)

Same-named skills are overridden by higher priority layers.
"""

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# YAML frontmatter pattern: starts with ---, ends with ---
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


@dataclass
class Skill:
    """Represents a single skill loaded from a SKILL.md file."""

    name: str
    description: str = ""
    path: Optional[Path] = None
    content: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Serialize to dict for tool registration."""
        return {
            "name": self.name,
            "description": self.description,
            "path": str(self.path) if self.path else None,
        }


class SkillLoader:
    """Loads and merges skills from three layers.

    Usage:
        from hermes_org.config import get_config
        config = get_config()
        loader = SkillLoader(config)
        skills = loader.load_skills("ou_user_001")
        for name, skill in skills.items():
            print(f"{name}: {skill.description}")
    """

    # Max lengths per the agentskills.io standard
    MAX_NAME_LENGTH = 64
    MAX_DESCRIPTION_LENGTH = 1024

    def __init__(self, config):
        self.config = config

    def load_skills(
        self,
        user_id: str,
        baseline_dir: Path | None = None,
        hermes_builtin_dir: Path | None = None,
    ) -> dict[str, Skill]:
        """Load all skills for a user, merged by priority.

        Args:
            user_id: Feishu open_id of the user.
            baseline_dir: Override baseline skills directory.
            hermes_builtin_dir: Override hermes builtin skills directory.

        Returns:
            Dict of {skill_name: Skill}, merged with user priority.
        """
        # Layer 3: Hermes builtin (lowest priority)
        hermes_builtin = {}
        builtin_path = hermes_builtin_dir or self._find_hermes_builtin()
        if builtin_path and builtin_path.exists():
            hermes_builtin = self._scan_directory(builtin_path)

        # Layer 2: Baseline (medium priority)
        baseline = {}
        bl_path = baseline_dir or self.config.skills_baseline_dir
        if bl_path.exists():
            baseline = self._scan_directory(bl_path)

        # Layer 1: User personal (highest priority)
        user = {}
        user_path = self.config.user_skills_dir(user_id)
        if user_path.exists():
            user = self._scan_directory(user_path)

        return self._merge_layers(
            hermes_builtin=hermes_builtin,
            baseline=baseline,
            user=user,
        )

    def _find_hermes_builtin(self) -> Optional[Path]:
        """Locate hermes builtin skills directory."""
        try:
            import hermes_constants
            return hermes_constants.get_skills_dir()
        except ImportError:
            # hermes may not be installed; builtins unavailable
            return None
        except Exception:
            return None

    def _merge_layers(
        self,
        hermes_builtin: dict[str, Skill],
        baseline: dict[str, Skill],
        user: dict[str, Skill],
    ) -> dict[str, Skill]:
        """Merge three layers, with higher layers overriding lower.

        Priority: user > baseline > hermes_builtin
        """
        merged: dict[str, Skill] = {}

        # Layer 3: hermes builtin (base)
        for name, skill in hermes_builtin.items():
            merged[name] = skill

        # Layer 2: baseline overrides builtin
        for name, skill in baseline.items():
            merged[name] = skill

        # Layer 1: user overrides everything
        for name, skill in user.items():
            merged[name] = skill

        logger.debug(
            "Loaded %d skills (builtin=%d + baseline=%d + user=%d → merged=%d)",
            len(merged),
            len(hermes_builtin),
            len(baseline),
            len(user),
        )
        return merged

    def _scan_directory(self, root: Path) -> dict[str, Skill]:
        """Recursively scan a directory for skill folders (those containing SKILL.md).

        Args:
            root: The root directory to scan.

        Returns:
            Dict of {skill_name: Skill}.
        """
        skills: dict[str, Skill] = {}

        if not root.exists() or not root.is_dir():
            return skills

        for item in sorted(root.rglob("SKILL.md")):
            skill_dir = item.parent
            skill = self._parse_skill(skill_dir)
            if skill:
                if skill.name in skills:
                    logger.debug(
                        "Duplicate skill '%s' in %s, using first found",
                        skill.name,
                        root,
                    )
                else:
                    skills[skill.name] = skill

        return skills

    def _parse_skill(self, skill_dir: Path) -> Optional[Skill]:
        """Parse a SKILL.md file into a Skill object.

        Args:
            skill_dir: Directory containing SKILL.md.

        Returns:
            Skill object, or None if SKILL.md doesn't exist.
        """
        skill_md = skill_dir / "SKILL.md"
        if not skill_md.exists():
            return None

        try:
            raw = skill_md.read_text(encoding="utf-8")
        except Exception as e:
            logger.warning("Failed to read %s: %s", skill_md, e)
            return None

        metadata: dict[str, Any] = {}
        body = raw

        # Parse YAML frontmatter
        match = _FRONTMATTER_RE.match(raw)
        if match:
            try:
                import yaml
                metadata = yaml.safe_load(match.group(1)) or {}
            except Exception:
                # Failed to parse frontmatter — treat entire file as content
                metadata = {}
            body = raw[match.end() :]

        # Determine name: frontmatter > directory name
        name = metadata.pop("name", None) or skill_dir.name
        name = str(name)[: self.MAX_NAME_LENGTH]

        # Determine description
        description = str(metadata.pop("description", "") or "")[: self.MAX_DESCRIPTION_LENGTH]

        return Skill(
            name=name,
            description=description,
            path=skill_dir,
            content=body.strip(),
            metadata=metadata,
        )
