import click

from .plugins import get_builtin_source, get_plugin_sources, list_pipeline_dirs


@click.command()
def cli_list():
    """List available brainsets, grouped by source."""
    click.echo("torch_brain (built-in):")
    for brainset_id in list_pipeline_dirs(get_builtin_source().pipelines_path):
        click.echo(f"- {brainset_id}")

    plugins = get_plugin_sources()
    for source in plugins:
        if source.error is not None:
            continue
        click.echo(
            f"\n{source.namespace} ({source.dist_name} {source.dist_version}, "
            "community plugin):"
        )
        for brainset_id in list_pipeline_dirs(source.pipelines_path):
            click.echo(f"- {source.namespace}:{brainset_id}")

    broken = [s for s in plugins if s.error is not None]
    if broken:
        click.echo("\nPlugins that could not be loaded:")
        for source in broken:
            click.echo(f"- {source.namespace} ({source.dist_name}): {source.error}")
