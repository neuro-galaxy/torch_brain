"""CLI commands for inspecting and installing bundled Agent Skills."""

import shutil
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any

import click
import yaml

try:  # Python 3.11+
    from importlib.resources.abc import Traversable
except ModuleNotFoundError:  # Python <3.11
    from importlib.abc import Traversable


BUNDLED_SKILLS_PATH = files("torch_brain") / ".agents" / "skills"


def parse_skill_frontmatter(text: str) -> dict[str, Any]:
    """Extract YAML frontmatter from a ``SKILL.md`` document."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            data = yaml.safe_load("\n".join(lines[1:i]))
            return data if isinstance(data, dict) else {}
    return {}


def list_bundled_skills() -> dict[str, Traversable]:
    """Map bundled skill names to their resource directories."""
    if not BUNDLED_SKILLS_PATH.is_dir():
        return {}
    ret: dict[str, Traversable] = {}
    for entry in sorted(BUNDLED_SKILLS_PATH.iterdir(), key=lambda p: p.name):
        if entry.is_dir() and not entry.name.startswith((".", "_")):
            if (entry / "SKILL.md").is_file():
                ret[entry.name] = entry
    return ret


@click.group()
def skill():
    """Inspect or install Agent Skills bundled with torch_brain."""


@skill.command("list")
def skill_list():
    """List bundled Agent Skills."""
    skills = list_bundled_skills()
    if not skills:
        raise click.ClickException("No bundled skills found in torch_brain.")
    for name, skill_dir in skills.items():
        meta = parse_skill_frontmatter((skill_dir / "SKILL.md").read_text("utf-8"))
        desc = " ".join(str(meta.get("description") or "").split())
        if desc:
            click.echo(f"{name}: {desc}")
        else:
            click.echo(name)


@skill.command("show")
@click.argument("name")
def skill_show(name: str):
    """Print the SKILL.md for a bundled skill."""
    skills = list_bundled_skills()
    if name not in skills:
        available = ", ".join(skills) or "none"
        raise click.ClickException(
            f"Unknown skill {name!r}. Available skills: {available}."
        )
    click.echo((skills[name] / "SKILL.md").read_text("utf-8"), nl=False)


@skill.command("install")
@click.argument("names", nargs=-1)
@click.option(
    "--target",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Destination directory (default: .agents/skills).",
)
@click.option(
    "--claude",
    is_flag=True,
    default=False,
    help="Install into .claude/skills instead of .agents/skills.",
)
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Overwrite existing skill directories in the target.",
)
def skill_install(
    names: tuple[str, ...],
    target: Path | None,
    claude: bool,
    force: bool,
):
    """Copy bundled Agent Skills into a project or agent skills directory."""
    if target is not None and claude:
        raise click.UsageError("Cannot combine --target and --claude.")

    skills = list_bundled_skills()
    if not skills:
        raise click.ClickException("No bundled skills found in torch_brain.")

    selected = list(dict.fromkeys(names)) if names else list(skills)
    unknown = [n for n in selected if n not in skills]
    if unknown:
        available = ", ".join(skills)
        raise click.ClickException(
            f"Unknown skill(s): {', '.join(unknown)}. Available skills: {available}."
        )

    dest_root = (
        target
        if target is not None
        else Path(".claude/skills" if claude else ".agents/skills")
    )

    if not force:
        existing = [
            n
            for n in selected
            if (dest_root / n).is_symlink() or (dest_root / n).exists()
        ]
        if existing:
            raise click.ClickException(
                f"Skill(s) already exist in {dest_root}: {', '.join(existing)}. "
                "Pass --force to overwrite."
            )

    dest_root.mkdir(parents=True, exist_ok=True)
    for name in selected:
        dest = dest_root / name
        with as_file(skills[name]) as src_path:
            src_resolved = src_path.resolve()
            dest_resolved = dest.resolve(strict=False)
            if dest_resolved == src_resolved or dest_resolved.is_relative_to(
                src_resolved
            ):
                raise click.ClickException(
                    f"Refusing to install {name!r} into its own bundled source directory ({dest})."
                )
            if dest.is_symlink() or dest.is_file():
                dest.unlink()
            elif dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(src_path, dest)
        click.echo(f"Installed {name} -> {dest}")
