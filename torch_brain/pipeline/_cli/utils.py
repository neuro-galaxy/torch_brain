import click

from torch_brain.pipeline.config import expand_path

from .plugins import get_builtin_source, get_plugin_sources, list_pipeline_dirs

__all__ = ["expand_path", "get_available_brainsets", "debug_echo"]


def get_available_brainsets() -> list[str]:
    """Built-in brainset names followed by ``<ns>:<id>`` names from healthy plugins."""
    names = list_pipeline_dirs(get_builtin_source().pipelines_path)
    for source in get_plugin_sources():
        if source.error is None:
            names.extend(
                f"{source.namespace}:{brainset_id}"
                for brainset_id in list_pipeline_dirs(source.pipelines_path)
            )
    return names


def debug_echo(msg: str, enable: bool):
    if enable:
        click.echo(f"DEBUG: {msg}")
