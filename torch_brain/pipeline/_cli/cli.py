import click

from .cli_check import check
from .cli_completion import install_completion
from .cli_config import config
from .cli_info import info
from .cli_list import cli_list
from .cli_prepare import prepare
from .cli_skill import skill


@click.group()
@click.option(
    "--install-completion",
    is_flag=True,
    is_eager=True,
    expose_value=False,
    callback=install_completion,
    help="Install shell tab completion and exit.",
)
def cli():
    """
    Brainsets CLI\n
    A command line interface for brainsets pipelines, plugins, and Agent Skills.

    \b
    Documentation: https://torch-brain.readthedocs.io
    Project page: https://github.com/neuro-galaxy/torch_brain
    """
    pass


cli.add_command(prepare)
cli.add_command(cli_list, name="list")
cli.add_command(config)
cli.add_command(info)
cli.add_command(check)
cli.add_command(skill)


if __name__ == "__main__":
    cli()
