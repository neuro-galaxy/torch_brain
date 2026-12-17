"""Discovery and resolution of brainset pipelines from built-ins and plugins.

Plugins register a package of pipelines under the ``brainsets.pipelines`` entry
point group, e.g. in ``pyproject.toml``::

    [project.entry-points."brainsets.pipelines"]
    my_ns = "my_pkg.pipelines"

Each ``<brainset_id>/pipeline.py`` folder in that package is then addressable
as ``my_ns:<brainset_id>``. Bare names (and ``torch_brain:<id>``) resolve to
built-in pipelines.
"""

import re
from collections import Counter
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import entry_points
from importlib.resources import files
from pathlib import Path

from torch_brain import __version__

ENTRY_POINT_GROUP = "brainsets.pipelines"
BUILTIN_NAMESPACE = "torch_brain"
NAMESPACE_PATTERN = re.compile(r"^[a-z0-9_]+$")

PIPELINES_PATH = Path(str(files("torch_brain.pipeline") / "brainsets-pipelines"))


class BrainsetNotFoundError(LookupError):
    pass


@dataclass(frozen=True)
class PipelineSource:
    """A package directory providing brainset pipelines.

    ``error`` is set (and ``pipelines_path`` may be ``None``) when the source
    could not be loaded.
    """

    namespace: str
    dist_name: str
    dist_version: str
    pipelines_path: Path | None
    error: str | None = None


@dataclass(frozen=True)
class ResolvedBrainset:
    brainset_id: str
    source: PipelineSource
    pipeline_dir: Path

    @property
    def is_builtin(self) -> bool:
        return self.source.namespace == BUILTIN_NAMESPACE


def list_pipeline_dirs(path: Path) -> list[str]:
    """Names of folders in ``path`` that contain a ``pipeline.py``."""
    return sorted(
        d.name
        for d in path.iterdir()
        if not d.name.startswith((".", "_")) and (d / "pipeline.py").is_file()
    )


def get_builtin_source() -> PipelineSource:
    return PipelineSource(
        namespace=BUILTIN_NAMESPACE,
        dist_name="torch_brain",
        dist_version=__version__,
        pipelines_path=PIPELINES_PATH,
    )


def _load_pipelines_path(module: str) -> Path:
    if ":" in module:
        raise ValueError(
            f"entry point must reference a package, not an object ('{module}')"
        )
    paths = list(getattr(import_module(module), "__path__", []))
    if len(paths) != 1 or not Path(paths[0]).is_dir():
        raise ValueError(f"'{module}' is not a package directory")
    return Path(paths[0])


def get_plugin_sources() -> list[PipelineSource]:
    """Discover installed plugins. Never raises: broken plugins carry an ``error``.

    If multiple distributions register the same namespace, all of them are
    reported as broken so resolution never depends on ``sys.path`` order.
    """
    eps = list(entry_points(group=ENTRY_POINT_GROUP))
    counts = Counter(ep.name for ep in eps)

    sources: list[PipelineSource] = []
    for ep in eps:
        dist_name = ep.dist.name
        dist_version = ep.dist.version

        path, error = None, None
        if not NAMESPACE_PATTERN.fullmatch(ep.name):
            error = "invalid namespace (must match [a-z0-9_]+)"
        elif ep.name == BUILTIN_NAMESPACE:
            error = f"namespace '{ep.name}' is reserved"
        elif counts[ep.name] > 1:
            others = ", ".join(
                sorted({other.dist.name for other in eps if other.name == ep.name})
            )
            error = f"namespace '{ep.name}' is claimed by multiple plugins ({others})"
        else:
            try:
                path = _load_pipelines_path(ep.value)
            except Exception as e:
                error = f"{type(e).__name__}: {e}"

        sources.append(PipelineSource(ep.name, dist_name, dist_version, path, error))

    return sources


def get_all_sources() -> list[PipelineSource]:
    return [get_builtin_source(), *get_plugin_sources()]


def split_name(name: str) -> tuple[str | None, str]:
    """Split ``'<ns>:<id>'`` into ``(ns, id)``; bare names give ``(None, id)``."""
    if ":" in name:
        namespace, _, brainset_id = name.partition(":")
        return namespace, brainset_id
    return None, name


def resolve_brainset(name: str) -> ResolvedBrainset:
    """Resolve a CLI brainset name to its pipeline directory.

    Raises:
        BrainsetNotFoundError: With a user-facing message.
    """
    namespace, brainset_id = split_name(name)

    if namespace in (None, BUILTIN_NAMESPACE):
        builtin = get_builtin_source()
        if brainset_id in list_pipeline_dirs(builtin.pipelines_path):
            return ResolvedBrainset(
                brainset_id, builtin, builtin.pipelines_path / brainset_id
            )
        if namespace is None:
            matches = [
                f"'{s.namespace}:{brainset_id}'"
                for s in _healthy(get_plugin_sources())
                if brainset_id in list_pipeline_dirs(s.pipelines_path)
            ]
            if matches:
                raise BrainsetNotFoundError(
                    f"Brainset '{name}' is not built-in. "
                    f"Did you mean {' or '.join(matches)}?"
                )
        raise BrainsetNotFoundError(
            f"Brainset '{name}' not found. "
            "Run 'brainsets list' to get the available list of brainsets."
        )

    source = next((s for s in get_plugin_sources() if s.namespace == namespace), None)
    if source is None:
        raise BrainsetNotFoundError(
            f"No installed plugin provides namespace '{namespace}'. "
            "Run 'brainsets list' to see installed plugins."
        )
    if source.error is not None:
        raise BrainsetNotFoundError(
            f"Plugin '{namespace}' ({source.dist_name}) could not be loaded: "
            f"{source.error}"
        )
    if brainset_id not in list_pipeline_dirs(source.pipelines_path):
        raise BrainsetNotFoundError(
            f"Brainset '{brainset_id}' not found in plugin '{namespace}'. "
            "Run 'brainsets list' to get the available list of brainsets."
        )
    return ResolvedBrainset(brainset_id, source, source.pipelines_path / brainset_id)


def find_duplicate_sources(resolved: ResolvedBrainset) -> list[str]:
    """Namespaces of other healthy sources that also provide this brainset_id.

    Since processed data is written to ``<processed_dir>/<brainset_id>/``, such
    brainsets would share an output folder.
    """
    return [
        s.namespace
        for s in _healthy(get_all_sources())
        if s.namespace != resolved.source.namespace
        and resolved.brainset_id in list_pipeline_dirs(s.pipelines_path)
    ]


def _healthy(sources: list[PipelineSource]) -> list[PipelineSource]:
    return [s for s in sources if s.error is None]
