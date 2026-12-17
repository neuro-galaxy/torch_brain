"""Tests for bundled Agent Skills and the `brainsets skill` CLI."""

import doctest
import re
from importlib.resources import as_file

import pytest
from click.testing import CliRunner

from torch_brain.pipeline._cli.cli import cli
from torch_brain.pipeline._cli.cli_skill import (
    list_bundled_skills,
    parse_skill_frontmatter,
)

EXPECTED_SKILLS = {"write-brainsets-plugin", "torch-brain-workflows"}
KEBAB_CASE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
MD_LINK = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


class TestBundledSkills:
    def test_expected_skills_present(self):
        skills = list_bundled_skills()
        assert EXPECTED_SKILLS.issubset(skills)

    def test_skill_frontmatter_and_references(self):
        skills = list_bundled_skills()
        assert skills

        for name, skill_dir in skills.items():
            text = (skill_dir / "SKILL.md").read_text("utf-8")
            assert len(text.splitlines()) <= 500, f"{name}/SKILL.md exceeds 500 lines"

            meta = parse_skill_frontmatter(text)
            assert meta.get("name") == name
            assert KEBAB_CASE.match(name)
            desc = meta.get("description")
            assert isinstance(desc, str) and desc.strip()

            for target in MD_LINK.findall(text):
                if target.startswith(("http://", "https://", "#")):
                    continue
                ref_path = target.split("#", 1)[0]
                if not ref_path:
                    continue
                assert (skill_dir / ref_path).is_file(), (
                    f"{name}/SKILL.md links missing file {ref_path!r}"
                )

    def test_workflow_reference_doctests(self):
        pytest.importorskip("torch")
        skill_dir = list_bundled_skills()["torch-brain-workflows"]
        with as_file(skill_dir / "references" / "data_and_sampling.md") as ref_file:
            result = doctest.testfile(
                str(ref_file),
                module_relative=False,
                optionflags=doctest.ELLIPSIS,
            )
        assert result.attempted > 0
        assert result.failed == 0


class TestSkillCLI:
    def test_list(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["skill", "list"])
        assert result.exit_code == 0, result.output
        for name in EXPECTED_SKILLS:
            assert f"{name}:" in result.output

    def test_show_valid(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["skill", "show", "write-brainsets-plugin"])
        assert result.exit_code == 0, result.output
        assert "name: write-brainsets-plugin" in result.output

    def test_show_unknown(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["skill", "show", "does-not-exist"])
        assert result.exit_code != 0
        assert "Unknown skill" in result.output

    def test_install_default_copies_all_skills(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        runner = CliRunner()
        result = runner.invoke(cli, ["skill", "install"])
        assert result.exit_code == 0, result.output

        for name in EXPECTED_SKILLS:
            installed = tmp_path / ".agents" / "skills" / name / "SKILL.md"
            assert installed.is_file()
            assert not installed.is_symlink()
        assert (
            tmp_path
            / ".agents"
            / "skills"
            / "write-brainsets-plugin"
            / "references"
            / "plugin_template.md"
        ).is_file()

    def test_install_claude_flag(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        runner = CliRunner()
        result = runner.invoke(
            cli, ["skill", "install", "--claude", "torch-brain-workflows"]
        )
        assert result.exit_code == 0, result.output
        assert (
            tmp_path / ".claude" / "skills" / "torch-brain-workflows" / "SKILL.md"
        ).is_file()
        assert not (tmp_path / ".claude" / "skills" / "write-brainsets-plugin").exists()

    def test_install_custom_target_and_force(self, tmp_path):
        dest = tmp_path / "custom_skills"
        runner = CliRunner()

        first = runner.invoke(
            cli,
            ["skill", "install", "--target", str(dest), "write-brainsets-plugin"],
        )
        assert first.exit_code == 0, first.output
        skill_md = dest / "write-brainsets-plugin" / "SKILL.md"
        assert skill_md.is_file()

        # Refuses overwrite without --force
        second = runner.invoke(
            cli,
            ["skill", "install", "--target", str(dest), "write-brainsets-plugin"],
        )
        assert second.exit_code != 0
        assert "already exist" in second.output

        # Overwrites with --force
        skill_md.write_text("stale", encoding="utf-8")
        third = runner.invoke(
            cli,
            [
                "skill",
                "install",
                "--target",
                str(dest),
                "--force",
                "write-brainsets-plugin",
            ],
        )
        assert third.exit_code == 0, third.output
        assert "name: write-brainsets-plugin" in skill_md.read_text("utf-8")

    @pytest.mark.parametrize(
        "args, expected_err",
        [
            (["--target", "out", "--claude"], "Cannot combine --target and --claude"),
            (["write-brainsets-plugin", "bogus"], "Unknown skill(s): bogus"),
        ],
    )
    def test_install_validation_errors(self, tmp_path, monkeypatch, args, expected_err):
        monkeypatch.chdir(tmp_path)
        runner = CliRunner()
        result = runner.invoke(cli, ["skill", "install", *args])
        assert result.exit_code != 0
        assert expected_err in result.output
        assert not (tmp_path / ".agents").exists()
        assert not (tmp_path / "out").exists()

    def test_install_deduplicates_names(self, tmp_path):
        dest = tmp_path / "skills"
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "skill",
                "install",
                "--target",
                str(dest),
                "write-brainsets-plugin",
                "write-brainsets-plugin",
            ],
        )
        assert result.exit_code == 0, result.output
        assert result.output.count("Installed write-brainsets-plugin") == 1

    def test_install_handles_existing_symlink_and_file(self, tmp_path):
        dest = tmp_path / "skills"
        dest.mkdir()
        runner = CliRunner()

        # Broken symlink blocks install without --force, replaced with --force
        broken = dest / "write-brainsets-plugin"
        broken.symlink_to(tmp_path / "nonexistent")
        res_no_force = runner.invoke(
            cli, ["skill", "install", "--target", str(dest), "write-brainsets-plugin"]
        )
        assert res_no_force.exit_code != 0
        assert "already exist" in res_no_force.output

        res_force = runner.invoke(
            cli,
            [
                "skill",
                "install",
                "--target",
                str(dest),
                "--force",
                "write-brainsets-plugin",
            ],
        )
        assert res_force.exit_code == 0, res_force.output
        assert not broken.is_symlink()
        assert (broken / "SKILL.md").is_file()

        # Regular file replaced with --force
        reg_file = dest / "torch-brain-workflows"
        reg_file.write_text("placeholder", encoding="utf-8")
        res_file = runner.invoke(
            cli,
            [
                "skill",
                "install",
                "--target",
                str(dest),
                "--force",
                "torch-brain-workflows",
            ],
        )
        assert res_file.exit_code == 0, res_file.output
        assert (reg_file / "SKILL.md").is_file()

    def test_install_refuses_self_overwrite(self):
        skill_dir = list_bundled_skills()["write-brainsets-plugin"]
        with as_file(skill_dir) as src_path:
            runner = CliRunner()
            result = runner.invoke(
                cli,
                [
                    "skill",
                    "install",
                    "--target",
                    str(src_path.parent),
                    "--force",
                    "write-brainsets-plugin",
                ],
            )
            assert result.exit_code != 0
            assert "own bundled source directory" in result.output
            assert (src_path / "SKILL.md").is_file()
