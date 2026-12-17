import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse
from urllib.request import url2pathname

import click

try:  # Python 3.11+
    import tomllib  # type: ignore[import-not-fount]
except ModuleNotFoundError:  # Python <3.11
    import tomli as tomllib  # type: ignore[import-not-found]

from click.shell_completion import CompletionItem

from torch_brain.pipeline.config import CONFIG_FILE, load_config

from .plugins import BrainsetNotFoundError, find_duplicate_sources, resolve_brainset
from .utils import expand_path, get_available_brainsets


def complete_brainset(ctx, param, incomplete):
    if ctx.params.get("local"):
        return [CompletionItem(incomplete, type="dir")]

    try:
        names = get_available_brainsets()
    except Exception:
        return []
    return [CompletionItem(name) for name in names if name.startswith(incomplete)]


@click.command(
    context_settings=dict(ignore_unknown_options=True, allow_extra_args=True)
)
@click.argument("brainset", type=str, shell_complete=complete_brainset)
@click.option("-c", "--cores", default=4, help="Number of cores to use. (default 4)")
@click.option(
    "--raw-dir",
    type=click.Path(file_okay=False),
    help="Path for storing raw data. Overrides config.",
)
@click.option(
    "--processed-dir",
    type=click.Path(file_okay=False),
    help="Path for storing processed brainset. Overrides config.",
)
@click.option(
    "--list",
    "list_flag_",
    is_flag=True,
    default=False,
    help="Print the manifest for the brainset and exit.",
)
@click.option(
    "--single",
    "-s",
    type=str,
    default=None,
    help="Prepare a single item from the manifest if provided. Value: manifest index id for the item.",
)
@click.option(
    "--local",
    is_flag=True,
    default=False,
    help=(
        "Prepare brainset with from a local pipeline. "
        "BRAINSET must then be set to the path of the local brainset pipeline directory."
    ),
)
@click.option(
    "--use-active-env",
    is_flag=True,
    default=False,
    help=(
        "Run the pipeline in the current Python environment instead of an "
        "isolated uv environment, even if it declares inline dependencies. "
        "Useful offline (e.g. on HPC clusters) when the dependencies are "
        "already installed."
    ),
)
@click.option(
    "--download-only",
    is_flag=True,
    default=False,
    help="Only download raw data, skip processing.",
)
@click.option(
    "-v",
    "--verbose",
    is_flag=True,
    default=False,
    help="Print debugging information.",
)
@click.pass_context
def prepare(
    ctx: click.Context,
    brainset: str,
    cores: int,
    verbose: bool,
    download_only: bool,
    list_flag_: bool,
    single: str,
    use_active_env: bool,
    raw_dir: str | None,
    processed_dir: str | None,
    local: bool,
):
    """Download and process a single brainset.

    Run 'brainsets list' to get a list of available brainsets.

    \b
    Examples:
    $ brainsets prepare pei_pandarinath_nlb_2021
    $ brainsets prepare pei_pandarinath_nlb_2021 --download-only
    $ brainsets prepare pei_pandarinath_nlb_2021 --cores 8 --raw-dir ~/data/raw --processed-dir ~/data/processed
    $ brainsets prepare pei_pandarinath_nlb_2021 --list
    $ brainsets prepare pei_pandarinath_nlb_2021 --single jenkins_maze_train
    $ brainsets prepare my_ns:my_brainset
    $ brainsets prepare ./my_local_brainsets_pipeline --local
    """

    # Get raw and processed dirs
    if raw_dir is None or processed_dir is None:
        config = load_config()
        if config is None:
            raise click.ClickException(
                f"Config not found or invalid at {CONFIG_FILE}. "
                "Please run `brainsets config set`."
            )
        raw_dir = expand_path(raw_dir or config["raw_dir"])
        processed_dir = expand_path(processed_dir or config["processed_dir"])
    else:
        raw_dir = expand_path(raw_dir)
        processed_dir = expand_path(processed_dir)

    plugin_dist_name = None
    if not local:
        try:
            resolved = resolve_brainset(brainset)
        except BrainsetNotFoundError as e:
            raise click.ClickException(str(e)) from None
        pipeline_dir = resolved.pipeline_dir
        source = resolved.source
        if resolved.is_builtin:
            click.echo(f"Preparing {resolved.brainset_id} (built-in)...")
        else:
            plugin_dist_name = source.dist_name
            click.echo(
                f"Preparing {source.namespace}:{resolved.brainset_id} (community "
                f"plugin from {source.dist_name} {source.dist_version})..."
            )
            duplicates = find_duplicate_sources(resolved)
            if duplicates:
                click.echo(
                    f"WARNING: '{resolved.brainset_id}' is also provided by "
                    f"{', '.join(duplicates)}; outputs share the same folder."
                )
    else:
        # Preparing using a local pipeline
        pipeline_dir = expand_path(brainset)
        click.echo(f"Preparing local pipeline: {pipeline_dir}")

    pipeline_filepath = pipeline_dir / "pipeline.py"

    click.echo(f"Raw data directory: {raw_dir}")
    click.echo(f"Processed data directory: {processed_dir}")

    inline_md = _read_inline_metadata(pipeline_filepath)
    if verbose:
        click.echo(f"Inline metadata: {inline_md}")

    # Arguments to run the pipeline through the runner
    runner_args = [
        "-m",
        "torch_brain.pipeline.runner",
        str(pipeline_filepath),
        f"--raw-dir={raw_dir}",
        f"--processed-dir={processed_dir}",
        f"-c{cores}",
        *(["--download-only"] if download_only else []),
        *(["--list"] if list_flag_ else []),
        *([f"--single={single}"] if single is not None else []),
        *ctx.args,  # extra arguments
    ]

    if use_active_env or inline_md is None:
        if use_active_env and inline_md is not None:
            click.echo(
                "WARNING: Running in the active environment (--use-active-env); "
                "the pipeline's inline dependencies must already be installed."
            )
        # Use the interpreter running this CLI, not whatever `python` is on PATH
        command = [sys.executable, *runner_args]
    else:
        # Additional dependencies / Python version specified in inline metadata
        # We need to create an isolated environment for the pipeline to ensure
        # that the pipeline runs with the correct dependencies and Python version.

        uv_prefix_command = [
            "uv",
            "run",
            "--directory",
            str(pipeline_dir),
            "--isolated",
            "--no-project",
        ]

        if "python-version" in inline_md:
            python_version = inline_md["python-version"]
            # Check that python_version is a string representing a single version
            # number (e.g., "3.10"), not a version range or other format
            # Reason: uv run sometimes fails (stalls) when version range is given
            if (
                not isinstance(python_version, str)
                or not python_version.strip().replace(".", "", 1).isdigit()
            ):
                raise click.ClickException(
                    f"Invalid python version in inline metadata: '{python_version}'. "
                    "Only a single version (e.g., '3.10') is allowed, not a range."
                )
            uv_prefix_command.extend(["--python", python_version])

        deps = inline_md.get("dependencies", [])

        # Ensure torch_brain (and the plugin providing the pipeline, if any) is
        # installed in the isolated env. If not already in the inline dependencies,
        # make a best guess at the install spec from the current installation.
        required_dists = ["torch_brain"]
        if plugin_dist_name is not None:
            required_dists.append(plugin_dist_name)
        for dist_name in required_dists:
            if _dist_in_dependencies(dist_name, deps):
                continue
            spec = _determine_install_spec(dist_name)
            click.echo(f"Detected {dist_name} installation from {spec}")

            if _is_local_dir(spec):
                # UV can be weird about caching local packages
                # So, if we want to recreate a local version of the package,
                # it is safer to do so in editable mode, which does not go
                # through UV's caching. This only works for directories
                # (not wheels or tarballs).
                uv_prefix_command.extend(["--with-editable", spec])
            else:
                deps.append(spec)

        if len(deps) > 0:
            uv_prefix_command.extend(["--with", ",".join(deps)])

        if verbose:
            uv_prefix_command.append("--verbose")

        # Plain `python` resolves to the isolated env's interpreter under `uv run`
        command = [*uv_prefix_command, "python", *runner_args]
        click.echo(f"Building temporary virtual environment for {pipeline_filepath}")

    if verbose:
        click.echo(f"Command: {command}")

    try:
        subprocess.run(
            command,
            check=True,
            capture_output=False,
            text=True,
        )

    except subprocess.CalledProcessError as e:
        click.echo(f"Error: Command failed with return code {e.returncode}")
        sys.exit(e.returncode or 1)
    except Exception as e:
        click.echo(f"Error: {str(e)}")
        sys.exit(1)


def _normalize_dist_name(name: str) -> str:
    """PEP 503 normalized distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _dist_in_dependencies(dist_name: str, dependencies: list[str]) -> bool:
    """Check if any dependency requirement is for the given distribution."""
    target = _normalize_dist_name(dist_name)
    for dep in dependencies:
        stripped = dep.strip()
        if not stripped:
            continue
        if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", stripped):
            parsed = urlparse(stripped)
            egg = parse_qs(parsed.fragment).get("egg")
            if egg:
                candidate = egg[0]
            else:
                segment = parsed.path.rstrip("/").rsplit("/", 1)[-1]
                candidate = segment.split("@", 1)[0].removesuffix(".git")
            if candidate and _normalize_dist_name(candidate) == target:
                return True
            continue
        match = re.match(r"([A-Za-z0-9][A-Za-z0-9._-]*)", stripped)
        if match and _normalize_dist_name(match.group(1)) == target:
            return True
    return False


def _is_local_dir(spec: str) -> bool:
    """Check if the given install spec is a local directory.

    Check if the given spec is a local directory path, either as a direct path or
    as a file URL. Robust to different OS path formats (Windows, Unix) and URL formats.

    Args:
        spec (str): The install spec to check.

    Returns:
        bool: True if the spec is a local directory, False otherwise.
    """

    if spec.startswith("file://"):
        parsed = urlparse(spec)
        if parsed.netloc not in ("", "localhost"):  # Reattach the netloc, if applicable
            path = url2pathname(f"//{parsed.netloc}{parsed.path}")
        else:
            path = url2pathname(parsed.path)
        is_local_dir = Path(path).is_dir()
    else:
        is_local_dir = False
    return is_local_dir


def _determine_install_spec(dist_name: str) -> str:
    """
    Determine how to install a distribution in the isolated pipeline environment.

    Priority:
    1. Detect current installation source (VCS, local dir, archive) from metadata
    2. Default (assume downloaded from PyPI, pinned to the installed version)
    """
    from importlib.metadata import PackageNotFoundError, version

    url_source = _detect_installation_url(dist_name)
    if url_source:
        return url_source

    try:
        return f"{dist_name}=={version(dist_name)}"
    except PackageNotFoundError:
        return dist_name


def _detect_installation_url(dist_name: str) -> str | None:
    """
    Detect if the given distribution was installed via something like
    pip install <url>, using its PEP 610 ``direct_url.json``.
    """

    from importlib.metadata import PackageNotFoundError, distribution

    try:
        dist = distribution(dist_name)
    except PackageNotFoundError:
        return None

    # Check direct_url.json in dist-info for installation source (PEP 610)
    raw = dist.read_text("direct_url.json")
    if not raw:
        return None

    direct_url = json.loads(raw)
    url_info = direct_url.get("url", "")
    if len(url_info) > 0:
        subdirectory = direct_url.get("subdirectory")
        if "vcs_info" in direct_url:
            # Pin the exact installed commit rather than a moving branch/tag
            vcs_info = direct_url["vcs_info"]
            vcs = vcs_info.get("vcs", "git")
            ref = vcs_info.get("commit_id") or vcs_info.get("requested_revision")
            spec = f"{vcs}+{url_info}@{ref}" if ref else f"{vcs}+{url_info}"
            if subdirectory:
                spec += f"#subdirectory={subdirectory}"
            return spec
        if "archive_info" in direct_url:
            # Local or remote wheel/sdist
            spec = f"{dist_name} @ {url_info}"
            if subdirectory:
                spec += f"#subdirectory={subdirectory}"
            return spec
        if subdirectory:
            return f"{url_info.rstrip('/')}/{quote(subdirectory.strip('/'))}"
        return url_info

    return None


_ALLOWED_INLINE_MD_KEYS = {
    "python-version",
    "dependencies",
}


def _read_inline_metadata(filepath: Path) -> dict | None:
    """
    Extract and parse the inline metadata block of type '# /// brainset-pipeline' from the given script file.

    Searches the specified file for a '# /// brainset-pipeline' block delimited by lines starting with '# /// brainset-pipeline'
    and ending with '# ///'. The contents between these markers are parsed as TOML and returned as a dict.
    If no such block is found, returns None.
    Raises ValueError if multiple 'brainset-pipeline' metadata blocks are found (following PEP 723).

    Implementation adapted from reference implementation in PEP 723:
    https://peps.python.org/pep-0723/#reference-implementation
    """
    with open(filepath, encoding="utf-8") as f:
        script = f.read()

    REGEX = r"(?m)^# /// (?P<type>[a-zA-Z0-9-]+)$\s(?P<content>(^#(| .*)$\s)+)^# ///$"
    name = "brainset-pipeline"
    matches = list(
        filter(lambda m: m.group("type") == name, re.finditer(REGEX, script))
    )
    if len(matches) > 1:
        raise ValueError(f"Multiple {name} blocks found")
    elif len(matches) == 1:
        content = "".join(
            line[2:] if line.startswith("# ") else line[1:]
            for line in matches[0].group("content").splitlines(keepends=True)
        )

        parsed = tomllib.loads(content)
        if not set(parsed.keys()).issubset(_ALLOWED_INLINE_MD_KEYS):
            unsupported_keys = set(parsed.keys()) - _ALLOWED_INLINE_MD_KEYS
            raise ValueError(
                f"Unsupported key(s) in brainset-pipeline metadata block: "
                f"{', '.join(unsupported_keys)}"
            )

        return parsed
    else:
        return None
