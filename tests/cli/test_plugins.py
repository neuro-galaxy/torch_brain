"""Seam tests for brainsets plugin discovery, resolution and CLI integration."""

import importlib
import json
import os
import sys
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml
from click.testing import CliRunner

from torch_brain.pipeline._cli import plugins
from torch_brain.pipeline._cli.cli import cli
from torch_brain.pipeline._cli.cli_prepare import complete_brainset
from torch_brain.pipeline._cli.plugins import (
    BUILTIN_NAMESPACE,
    ENTRY_POINT_GROUP,
    PIPELINES_PATH,
    BrainsetNotFoundError,
    find_duplicate_sources,
    get_plugin_sources,
    list_pipeline_dirs,
    resolve_brainset,
    split_name,
)
from torch_brain.pipeline._cli.utils import get_available_brainsets
from torch_brain.pipeline.config import get_processed_dir

BUILTIN_ID = "pei_pandarinath_nlb_2021"

INLINE_MD = """# /// brainset-pipeline
# python-version = "3.11"
# dependencies = [{deps}]
# ///
"""


@pytest.fixture
def make_package(tmp_path, monkeypatch):
    """Create an importable plugin package ``<pkg>.pipelines`` with pipelines."""
    root = tmp_path / "site"
    root.mkdir()
    monkeypatch.syspath_prepend(str(root))

    def _make(pkg, brainset_ids, inline_deps=None):
        pipelines = root / pkg / "pipelines"
        pipelines.mkdir(parents=True)
        (root / pkg / "__init__.py").write_text("")
        (pipelines / "__init__.py").write_text("")
        header = "" if inline_deps is None else INLINE_MD.format(deps=inline_deps)
        for brainset_id in brainset_ids:
            (pipelines / brainset_id).mkdir()
            (pipelines / brainset_id / "pipeline.py").write_text(header)
        importlib.invalidate_caches()
        return f"{pkg}.pipelines"

    yield _make

    # Forget modules imported from this test's packages
    for name, module in list(sys.modules.items()):
        if (getattr(module, "__file__", None) or "").startswith(str(root)):
            del sys.modules[name]


def entry_point(namespace, value, dist_name="plug-dist", version="1.0"):
    dist = SimpleNamespace(name=dist_name, version=version)
    return SimpleNamespace(name=namespace, value=value, dist=dist)


@pytest.fixture(autouse=True)
def set_entry_points(monkeypatch):
    """Control installed plugins; defaults to none (isolates from the real env)."""

    def _set(*eps):
        monkeypatch.setattr(
            plugins,
            "entry_points",
            lambda group: list(eps) if group == ENTRY_POINT_GROUP else [],
        )

    _set()
    return _set


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


class TestDiscovery:
    def test_discovers_plugin_pipelines(self, make_package, set_entry_points):
        module = make_package("plug_ok", ["foo", "bar"])
        set_entry_points(entry_point("myns", module))

        (source,) = get_plugin_sources()
        assert source.error is None
        assert source.namespace == "myns"
        assert (source.dist_name, source.dist_version) == ("plug-dist", "1.0")
        assert list_pipeline_dirs(source.pipelines_path) == ["bar", "foo"]

    def test_list_pipeline_dirs_ignores_private_and_non_pipelines(self, tmp_path):
        for name in ["good", "_private", ".hidden", "no_pipeline"]:
            (tmp_path / name).mkdir()
        for name in ["good", "_private", ".hidden"]:
            (tmp_path / name / "pipeline.py").write_text("")
        (tmp_path / "file.py").write_text("")

        assert list_pipeline_dirs(tmp_path) == ["good"]

    @pytest.mark.parametrize(
        "namespace, value, error",
        [
            ("Bad-NS", "plug_err.pipelines", "invalid namespace"),
            (BUILTIN_NAMESPACE, "plug_err.pipelines", "reserved"),
            ("myns", "plug_err.pipelines:obj", "not an object"),
            ("myns", "does_not_exist_pkg.pipelines", "ModuleNotFoundError"),
            ("myns", "plug_err_single", "not a package directory"),
        ],
    )
    def test_broken_entry_points_are_recorded(
        self, make_package, set_entry_points, tmp_path, namespace, value, error
    ):
        make_package("plug_err", ["foo"])
        (tmp_path / "site" / "plug_err_single.py").write_text("")
        set_entry_points(entry_point(namespace, value))

        (source,) = get_plugin_sources()
        assert source.pipelines_path is None
        assert error in source.error
        # Broken plugins never break listing
        assert get_available_brainsets() == list_pipeline_dirs(PIPELINES_PATH)

    def test_duplicate_namespace_marks_all_colliding_plugins_broken(
        self, make_package, set_entry_points
    ):
        first = make_package("plug_first", ["foo"])
        second = make_package("plug_second", ["bar"])
        set_entry_points(
            entry_point("myns", first, dist_name="first-dist"),
            entry_point("myns", second, dist_name="second-dist"),
        )

        sources = get_plugin_sources()
        assert len(sources) == 2
        for source in sources:
            assert source.pipelines_path is None
            assert "claimed by multiple plugins" in source.error
            assert "first-dist" in source.error and "second-dist" in source.error
        for brainset in ("myns:foo", "myns:bar"):
            with pytest.raises(BrainsetNotFoundError, match="could not be loaded"):
                resolve_brainset(brainset)


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


class TestResolution:
    @pytest.fixture
    def plugin(self, make_package, set_entry_points):
        set_entry_points(entry_point("myns", make_package("plug_res", ["foo"])))

    @pytest.mark.parametrize(
        "name, expected",
        [
            ("foo", (None, "foo")),
            ("myns:foo", ("myns", "foo")),
            ("torch_brain:foo", ("torch_brain", "foo")),
        ],
    )
    def test_split_name(self, name, expected):
        assert split_name(name) == expected

    @pytest.mark.parametrize("name", [BUILTIN_ID, f"torch_brain:{BUILTIN_ID}"])
    def test_builtin(self, plugin, name):
        resolved = resolve_brainset(name)
        assert resolved.is_builtin
        assert resolved.brainset_id == BUILTIN_ID
        assert resolved.pipeline_dir == PIPELINES_PATH / BUILTIN_ID

    def test_plugin(self, plugin):
        resolved = resolve_brainset("myns:foo")
        assert not resolved.is_builtin
        assert resolved.source.namespace == "myns"
        assert (resolved.pipeline_dir / "pipeline.py").is_file()

    @pytest.mark.parametrize(
        "name, message",
        [
            ("foo", "Did you mean 'myns:foo'?"),
            ("torch_brain:foo", "not found"),
            ("unknown_id", "not found"),
            ("otherns:foo", "No installed plugin provides namespace 'otherns'"),
            ("myns:unknown_id", "not found in plugin 'myns'"),
        ],
    )
    def test_not_found(self, plugin, name, message):
        with pytest.raises(BrainsetNotFoundError, match=message):
            resolve_brainset(name)

    def test_broken_plugin_errors_on_resolve(self, set_entry_points):
        set_entry_points(entry_point("myns", "does_not_exist_pkg.pipelines"))
        with pytest.raises(BrainsetNotFoundError, match="could not be loaded"):
            resolve_brainset("myns:foo")

    def test_find_duplicate_sources(self, make_package, set_entry_points):
        set_entry_points(
            entry_point("ns_a", make_package("plug_a", [BUILTIN_ID, "only_a"])),
            entry_point("ns_b", make_package("plug_b", [BUILTIN_ID])),
        )
        duplicates = find_duplicate_sources(resolve_brainset(f"ns_a:{BUILTIN_ID}"))
        assert duplicates == [BUILTIN_NAMESPACE, "ns_b"]
        assert find_duplicate_sources(resolve_brainset("ns_a:only_a")) == []


# ---------------------------------------------------------------------------
# CLI: list and completion
# ---------------------------------------------------------------------------


def test_cli_list_groups_sources(make_package, set_entry_points):
    set_entry_points(
        entry_point("myns", make_package("plug_list", ["foo"]), "my-dist", "1.2"),
        entry_point("Bad", "plug_list.pipelines", "bad-dist"),
    )

    result = CliRunner().invoke(cli, ["list"])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()

    assert lines[0] == "torch_brain (built-in):"
    assert f"- {BUILTIN_ID}" in lines
    plugin_header = lines.index("myns (my-dist 1.2, community plugin):")
    assert lines[plugin_header + 1] == "- myns:foo"
    broken_header = lines.index("Plugins that could not be loaded:")
    assert broken_header > plugin_header
    assert lines[broken_header + 1].startswith("- Bad (bad-dist): invalid namespace")


def test_shell_completion_includes_qualified_plugin_names(
    make_package, set_entry_points
):
    set_entry_points(entry_point("myns", make_package("plug_comp", ["foo", "bar"])))
    ctx = SimpleNamespace(params={})

    assert [c.value for c in complete_brainset(ctx, None, "myns:")] == [
        "myns:bar",
        "myns:foo",
    ]
    assert [c.value for c in complete_brainset(ctx, None, "pei_")] == [BUILTIN_ID]


# ---------------------------------------------------------------------------
# CLI: prepare
# ---------------------------------------------------------------------------


def _normalize(name):
    return name.replace("_", "-").lower()


@pytest.fixture
def fake_distributions():
    """Patch importlib.metadata.distribution with fakes keyed by dist name.

    Values are PEP 610 direct_url dicts, or None for a plain index install.
    """

    def _install(direct_urls):
        dists = {}
        for name, direct_url in direct_urls.items():
            payload = None if direct_url is None else json.dumps(direct_url)
            dists[_normalize(name)] = SimpleNamespace(
                read_text=lambda fname, payload=payload: (
                    payload if fname == "direct_url.json" else None
                ),
                version="1.0",
            )

        def _distribution(name):
            try:
                return dists[_normalize(name)]
            except KeyError:
                raise PackageNotFoundError(name) from None

        return patch("importlib.metadata.distribution", side_effect=_distribution)

    return _install


def run_prepare(tmp_path, *args):
    """Invoke `brainsets prepare` and return (result, command passed to subprocess)."""
    dirs = [
        f"--raw-dir={tmp_path / 'raw'}",
        f"--processed-dir={tmp_path / 'processed'}",
    ]
    with patch(
        "torch_brain.pipeline._cli.cli_prepare.subprocess.run",
        return_value=MagicMock(returncode=0),
    ) as mock_run:
        result = CliRunner().invoke(cli, ["prepare", *args, *dirs])
    command = mock_run.call_args[0][0] if mock_run.called else None
    return result, command


def with_arg(command):
    return command[command.index("--with") + 1]


class TestPrepare:
    def test_plugin_runs_in_active_env_without_inline_metadata(
        self, make_package, set_entry_points, tmp_path
    ):
        set_entry_points(entry_point("myns", make_package("plug_active", ["foo"])))

        result, command = run_prepare(tmp_path, "myns:foo")
        assert result.exit_code == 0, result.output
        assert "community plugin from plug-dist 1.0" in result.output
        assert command[0] == sys.executable
        assert "uv" not in command
        assert command[1:3] == ["-m", "torch_brain.pipeline.runner"]

    def test_use_active_env_skips_uv(self, tmp_path):
        result, command = run_prepare(tmp_path, BUILTIN_ID, "--use-active-env")
        assert result.exit_code == 0, result.output
        assert "(built-in)" in result.output
        assert "--use-active-env" in result.output
        assert command[0] == sys.executable
        assert "uv" not in command

    @pytest.mark.parametrize(
        "plugin_direct_url, expected",
        [
            (None, "plug-dist==1.0"),
            (
                {
                    "url": "https://gitlab.com/me/plug.git",
                    "vcs_info": {
                        "vcs": "git",
                        "commit_id": "abc123",
                        "requested_revision": "main",
                    },
                },
                "git+https://gitlab.com/me/plug.git@abc123",
            ),
            (
                {
                    "url": "https://github.com/org/mono.git",
                    "vcs_info": {"vcs": "git", "commit_id": "def456"},
                    "subdirectory": "packages/plug",
                },
                "git+https://github.com/org/mono.git@def456#subdirectory=packages/plug",
            ),
            (
                {
                    "url": "file:///wheels/plug_dist-1.0-py3-none-any.whl",
                    "archive_info": {},
                },
                "plug-dist @ file:///wheels/plug_dist-1.0-py3-none-any.whl",
            ),
            (
                {"url": "file:///sdists/plug_dist-1.0.tar.gz", "archive_info": {}},
                "plug-dist @ file:///sdists/plug_dist-1.0.tar.gz",
            ),
            (
                {
                    "url": "file:///sdists/mono.zip",
                    "archive_info": {},
                    "subdirectory": "packages/plug",
                },
                "plug-dist @ file:///sdists/mono.zip#subdirectory=packages/plug",
            ),
        ],
        ids=["pypi", "vcs", "vcs_subdir", "wheel", "sdist", "archive_subdir"],
    )
    def test_isolated_env_injects_torch_brain_and_plugin(
        self,
        make_package,
        set_entry_points,
        fake_distributions,
        tmp_path,
        plugin_direct_url,
        expected,
    ):
        module = make_package("plug_iso", ["foo"], inline_deps='"mne"')
        set_entry_points(entry_point("myns", module))

        dists = {"torch_brain": None, "plug-dist": plugin_direct_url}
        with fake_distributions(dists):
            result, command = run_prepare(tmp_path, "myns:foo")

        assert result.exit_code == 0, result.output
        assert command[:2] == ["uv", "run"]
        assert "--isolated" in command
        # Isolation is never bypassed by an absolute interpreter path
        assert sys.executable not in command
        assert command[command.index("-m") - 1] == "python"
        assert with_arg(command).split(",") == ["mne", "torch_brain==1.0", expected]

    def test_isolated_env_local_dir_is_editable(
        self, make_package, set_entry_points, fake_distributions, tmp_path
    ):
        module = make_package("plug_dir", ["foo"], inline_deps='"mne"')
        set_entry_points(entry_point("myns", module))
        src = tmp_path / "plug_src"
        src.mkdir()

        dists = {
            "torch_brain": None,
            "plug-dist": {"url": src.as_uri(), "dir_info": {"editable": True}},
        }
        with fake_distributions(dists):
            result, command = run_prepare(tmp_path, "myns:foo")

        assert result.exit_code == 0, result.output
        assert command[command.index("--with-editable") + 1] == src.as_uri()
        assert with_arg(command).split(",") == ["mne", "torch_brain==1.0"]

    def test_isolated_env_local_dir_with_subdirectory(
        self, make_package, set_entry_points, fake_distributions, tmp_path
    ):
        module = make_package("plug_dir_sub", ["foo"], inline_deps='"mne"')
        set_entry_points(entry_point("myns", module))
        repo = tmp_path / "mono"
        pkg = repo / "packages" / "plug"
        pkg.mkdir(parents=True)

        dists = {
            "torch_brain": None,
            "plug-dist": {
                "url": repo.as_uri(),
                "dir_info": {"editable": True},
                "subdirectory": "packages/plug",
            },
        }
        with fake_distributions(dists):
            result, command = run_prepare(tmp_path, "myns:foo")

        assert result.exit_code == 0, result.output
        assert command[command.index("--with-editable") + 1] == pkg.as_uri()
        assert with_arg(command).split(",") == ["mne", "torch_brain==1.0"]

    def test_isolated_env_skips_dists_already_in_deps(
        self, make_package, set_entry_points, fake_distributions, tmp_path
    ):
        module = make_package(
            "plug_deps", ["foo"], inline_deps='"Plug_Dist>=1", "torch-brain"'
        )
        set_entry_points(entry_point("myns", module))

        with fake_distributions({"torch_brain": None, "plug-dist": None}):
            result, command = run_prepare(tmp_path, "myns:foo")

        assert result.exit_code == 0, result.output
        assert "Detected" not in result.output
        assert with_arg(command).split(",") == ["Plug_Dist>=1", "torch-brain"]

    def test_isolated_env_recognizes_bare_vcs_url_overrides(
        self, make_package, set_entry_points, fake_distributions, tmp_path
    ):
        bare_tb = "git+https://github.com/neuro-galaxy/torch_brain.git@other-branch"
        bare_plug = "git+https://github.com/me/fork.git@v2#egg=plug_dist"
        other_dep = "other_pkg @ git+https://github.com/neuro-galaxy/torch_brain.git"
        module = make_package(
            "plug_bare",
            ["foo"],
            inline_deps=f'"{bare_tb}", "{bare_plug}", "{other_dep}"',
        )
        set_entry_points(entry_point("myns", module))

        with fake_distributions({"torch_brain": None, "plug-dist": None}):
            result, command = run_prepare(tmp_path, "myns:foo")

        assert result.exit_code == 0, result.output
        assert "Detected" not in result.output
        assert with_arg(command).split(",") == [bare_tb, bare_plug, other_dep]

    def test_isolated_env_named_dep_url_does_not_false_match(
        self, make_package, set_entry_points, fake_distributions, tmp_path
    ):
        other_dep = "other_pkg @ git+https://github.com/neuro-galaxy/torch_brain.git"
        module = make_package("plug_nomatch", ["foo"], inline_deps=f'"{other_dep}"')
        set_entry_points(entry_point("myns", module))

        with fake_distributions({"torch_brain": None, "plug-dist": None}):
            result, command = run_prepare(tmp_path, "myns:foo")

        assert result.exit_code == 0, result.output
        assert with_arg(command).split(",") == [
            other_dep,
            "torch_brain==1.0",
            "plug-dist==1.0",
        ]

    def test_duplicate_brainset_id_warns(
        self, make_package, set_entry_points, tmp_path
    ):
        set_entry_points(
            entry_point("myns", make_package("plug_warn", [BUILTIN_ID])),
        )

        result, _ = run_prepare(tmp_path, f"myns:{BUILTIN_ID}")
        assert result.exit_code == 0, result.output
        assert (
            f"WARNING: '{BUILTIN_ID}' is also provided by {BUILTIN_NAMESPACE}"
            in result.output
        )

    def test_bare_plugin_name_hints_qualified_name(
        self, make_package, set_entry_points, tmp_path
    ):
        set_entry_points(entry_point("myns", make_package("plug_hint", ["foo"])))

        result, command = run_prepare(tmp_path, "foo")
        assert result.exit_code != 0
        assert "Did you mean 'myns:foo'?" in result.output
        assert command is None

    def test_active_env_real_subprocess_smoke(
        self, make_package, set_entry_points, tmp_path, monkeypatch, capfd
    ):
        """End-to-end active-env run through the real runner subprocess."""
        module = make_package("plug_smoke", ["foo"])
        pipeline_dir = tmp_path / "site" / "plug_smoke" / "pipelines" / "foo"
        (pipeline_dir / "helper.py").write_text('ITEMS = ["rec_01", "rec_02"]\n')
        (pipeline_dir / "pipeline.py").write_text(
            "import pandas as pd\n"
            "from torch_brain.pipeline import BrainsetPipeline\n"
            "from plug_smoke.pipelines.foo.helper import ITEMS\n\n"
            "class Pipeline(BrainsetPipeline):\n"
            "    brainset_id = 'foo'\n"
            "    @classmethod\n"
            "    def get_manifest(cls, raw_dir, args):\n"
            "        return pd.DataFrame({'id': ITEMS}).set_index('id')\n"
            "    def download(self, item): pass\n"
            "    def process(self, item): pass\n"
        )
        set_entry_points(entry_point("myns", module))

        # Expose the temporary fake plugin package to the child interpreter
        existing = os.environ.get("PYTHONPATH", "")
        entries = [str(tmp_path / "site"), *([existing] if existing else [])]
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join(entries))
        monkeypatch.chdir(tmp_path)

        result = CliRunner().invoke(
            cli,
            [
                "prepare",
                "myns:foo",
                "--list",
                f"--raw-dir={tmp_path / 'raw'}",
                f"--processed-dir={tmp_path / 'processed'}",
            ],
        )
        assert result.exit_code == 0, result.output
        out = capfd.readouterr().out
        assert "Discovered 2 manifest items." in out
        assert "rec_01" in out and "rec_02" in out


# ---------------------------------------------------------------------------
# get_processed_dir
# ---------------------------------------------------------------------------


def test_get_processed_dir_expands_user_and_env(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("BRAINSETS_TEST_SUBDIR", "lab")
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {"raw_dir": "raw", "processed_dir": "~/$BRAINSETS_TEST_SUBDIR/processed"}
        )
    )

    assert get_processed_dir(config) == str(tmp_path / "home" / "lab" / "processed")


def test_get_processed_dir_missing_config(tmp_path):
    with pytest.raises(FileNotFoundError, match="brainsets config set"):
        get_processed_dir(tmp_path / "missing.yaml")
