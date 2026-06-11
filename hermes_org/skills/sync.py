"""Baseline skill synchronization with manifest-based change tracking.

Uses a JSON manifest to track which baseline skills have been synced and
their content hashes. User-modified skills are preserved (not overwritten).

Manifest format:
  {
    "skill_name": "<md5_hash_of_all_files>",
    ...
  }
"""

import hashlib
import json
import logging
import shutil
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = ".baseline_manifest.json"


class SkillsSyncer:
    """Syncs baseline skills to a target directory with change tracking.

    When the baseline changes, skills that haven't been user-modified
    are updated. User-customized skills are preserved.

    Usage:
        from hermes_org.config import get_config
        config = get_config()
        syncer = SkillsSyncer(target_dir=config.skills_baseline_dir)
        result = syncer.sync(baseline_source)
    """

    def __init__(self, target_dir: Path):
        self.target_dir = Path(target_dir)
        self.target_dir.mkdir(parents=True, exist_ok=True)
        self._manifest_path = self.target_dir / MANIFEST_FILENAME

    def sync(self, baseline_dir: Path) -> dict:
        """Synchronize baseline skills to the target directory.

        Args:
            baseline_dir: Source directory containing baseline skills.

        Returns:
            Dict with sync result: {"added": N, "updated": N, "skipped": N, "removed": N}.
        """
        baseline_dir = Path(baseline_dir)
        result = {"added": 0, "updated": 0, "skipped": 0, "removed": 0}

        # Read current manifest
        manifest = self._read_manifest()

        # Scan baseline for skills (directories containing SKILL.md)
        baseline_skills = self._scan_skills(baseline_dir)

        # Compute new hashes for all baseline skills
        new_manifest: dict[str, str] = {}
        for name, source_dir in baseline_skills.items():
            new_hash = self._compute_hash(source_dir)
            new_manifest[name] = new_hash

            target_skill_dir = self.target_dir / name
            old_hash = manifest.get(name)

            if not target_skill_dir.exists():
                # New skill — copy
                self._copy_skill(source_dir, target_skill_dir)
                result["added"] += 1
                logger.info("Added baseline skill: %s", name)
            elif old_hash is None:
                # Exists but no manifest record — check if user-modified
                current_hash = self._compute_hash(target_skill_dir)
                if current_hash == new_hash:
                    # Same content, just record it
                    result["skipped"] += 1
                else:
                    # Different content — could be user-modified, skip
                    result["skipped"] += 1
                    logger.debug("Skipping %s: unknown origin, preserving user version", name)
            elif old_hash != new_hash:
                # Baseline changed — check if user modified
                current_hash = self._compute_hash(target_skill_dir)
                if current_hash == old_hash:
                    # User hasn't modified — safe to update
                    shutil.rmtree(target_skill_dir)
                    self._copy_skill(source_dir, target_skill_dir)
                    result["updated"] += 1
                    logger.info("Updated baseline skill: %s", name)
                else:
                    # User modified — preserve
                    result["skipped"] += 1
                    logger.debug("Skipping %s: user has custom modifications", name)
            else:
                # Same hash — no change
                result["skipped"] += 1

        # Remove stale manifest entries (skills removed from baseline)
        for old_name in list(manifest.keys()):
            if old_name not in baseline_skills:
                del manifest[old_name]
                result["removed"] += 1
                logger.info("Removed from manifest: %s (no longer in baseline)", old_name)

        # Write updated manifest
        self._write_manifest(new_manifest)

        return result

    def _scan_skills(self, directory: Path) -> dict[str, Path]:
        """Find all skill directories (containing SKILL.md) in a directory.

        Returns:
            Dict of {skill_name: skill_directory_path}.
        """
        skills: dict[str, Path] = {}
        if not directory.exists():
            return skills

        for skill_md in sorted(directory.rglob("SKILL.md")):
            skill_dir = skill_md.parent
            # Determine skill name from SKILL.md frontmatter, fall back to dirname
            name = self._get_skill_name(skill_dir)
            # For nested dirs, prefer exact leaf name from frontmatter
            if name in skills:
                logger.debug("Duplicate skill name '%s', using first found", name)
            else:
                skills[name] = skill_dir

        return skills

    def _get_skill_name(self, skill_dir: Path) -> str:
        """Extract skill name from SKILL.md frontmatter, or use directory name."""
        skill_md = skill_dir / "SKILL.md"
        try:
            content = skill_md.read_text(encoding="utf-8")
        except Exception:
            return skill_dir.name

        # Try to parse YAML frontmatter for the name field
        import re
        match = re.match(r"^---\s*\n(.*?)\n---", content, re.DOTALL)
        if match:
            try:
                import yaml
                fm = yaml.safe_load(match.group(1))
                if fm and "name" in fm:
                    return str(fm["name"])
            except Exception:
                pass

        return skill_dir.name

    def _compute_hash(self, directory: Path) -> str:
        """Compute MD5 hash of all files in a directory."""
        hasher = hashlib.md5()
        if not directory.exists():
            return hasher.hexdigest()
        for f in sorted(directory.rglob("*")):
            if f.is_file():
                hasher.update(f.read_bytes())
        return hasher.hexdigest()

    def _copy_skill(self, source: Path, target: Path) -> None:
        """Copy a skill directory from source to target."""
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target)

    def _read_manifest(self) -> dict[str, str]:
        """Read the manifest JSON file."""
        if not self._manifest_path.exists():
            return {}
        try:
            return json.loads(self._manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            logger.warning("Corrupted manifest, starting fresh")
            return {}

    def _write_manifest(self, manifest: dict[str, str]) -> None:
        """Write the manifest JSON file."""
        self._manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
