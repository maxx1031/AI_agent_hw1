import logging
import os
from pathlib import Path
from typing import Optional
import click
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.prompt import Prompt
from rich.rule import Rule
from rich.table import Table
from rich.align import Align
from rich.text import Text
from dotenv import load_dotenv
from simplecoder.agent import Agent

# Load environment variables from .env file
env_path = Path(__file__).parent.parent / '.env'
load_dotenv(dotenv_path=env_path)

logging.basicConfig(level=logging.ERROR)
console = Console()

VERSION = "0.1.0"


def _print_welcome(model: str) -> None:
    """Print a Claude Code-style welcome screen."""
    cwd = os.getcwd()

    # ASCII logo
    logo_lines = [
        " ____  _                 _       ____          _",
        "/ ___|(_)_ __ ___  _ __ | | ___ / ___|___   __| | ___ _ __",
        r"\\___ \\| | '_ ` _ \\| '_ \\| |/ _ \\ |   / _ \\ / _` |/ _ \\ '__|",
        " ___) | | | | | | | |_) | |  __/ |__| (_) | (_| |  __/ |",
        r"|____/|_|_| |_| |_| .__/|_|\\___|\\_____\\___/ \\__,_|\\___|_|",
        "                   |_|",
    ]

    logo = Text()
    for line in logo_lines:
        logo.append(line + "\n", style="bold cyan")

    console.print()
    console.print(Align.center(logo))
    console.print()

    # Info line
    info = Text()
    info.append("  v" + VERSION, style="dim")
    info.append("  |  ", style="dim")
    info.append("model: ", style="dim")
    info.append(model, style="bold green")
    info.append("  |  ", style="dim")
    info.append("cwd: ", style="dim")
    info.append(cwd, style="bold yellow")
    console.print(Align.center(info))
    console.print()

    console.print(Rule(style="dim"))
    console.print()

    # Shortcuts table
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column(style="bold cyan", no_wrap=True)
    table.add_column(style="dim")
    table.add_row("exit / quit / q", "Exit the session")
    table.add_row("Ctrl+C", "Interrupt current task")

    console.print(Align.center(table))
    console.print()
    console.print(Rule(style="dim"))
    console.print()


def main():
    """Entry point for the simple coder agent."""
    cli()


@click.command()
@click.option(
    "--model",
    default="gpt-4o",
    help="LLM model to use"
)
@click.option(
    "--max-iterations",
    default=10,
    type=int,
    help="Maximum number of ReAct iterations"
)
@click.option(
    "--verbose",
    is_flag=True,
    help="Enable verbose output"
)
@click.option(
    "--interactive/--no-interactive",
    default=True,
    help="Run in interactive mode"
)
@click.option(
    "--use-planning",
    is_flag=True,
    help="Enable planning and task decomposition"
)
@click.option(
    "--use-rag",
    is_flag=True,
    help="Enable RAG"
)
@click.option(
    "--rag-embedder",
    default="text-embedding-3-small",
    help="Embedding model for RAG"
)
@click.option(
    "--rag-index-pattern",
    default="**/*.py",
    help="File pattern for RAG"
)
@click.argument(
    "task",
    required=False
)
def cli(
    model: str,
    max_iterations: int,
    verbose: bool,
    interactive: bool,
    use_planning: bool,
    use_rag: bool,
    rag_embedder: str,
    rag_index_pattern: str,
    task: Optional[str]
) -> None:
    """A simple coding agent."""
    agent = Agent(
        model=model,
        max_iterations=max_iterations,
        verbose=verbose,
        use_planning=use_planning,
        use_rag=use_rag,
        rag_embedder=rag_embedder,
        rag_index_pattern=rag_index_pattern
    )

    if task:
        response = agent.run(task)
        console.print(Panel(Markdown(response), title="[bold green]Agent Response[/bold green]", border_style="green"))
        return

    if interactive:
        _print_welcome(model)

        while True:
            user_input = Prompt.ask("[bold blue]>[/bold blue]")

            if user_input.lower() in ["exit", "quit", "q"]:
                console.print("[yellow]Goodbye![/yellow]")
                break

            response = agent.run(user_input)
            console.print()
            console.print(Panel(
                Markdown(response),
                title="[bold green]Agent[/bold green]",
                border_style="green"
            ))
            console.print()


if __name__ == "__main__":
    main()
