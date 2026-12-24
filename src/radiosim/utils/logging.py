"""Logging utilities for RadioSim.

Provides consistent logging configuration with rich console output.
"""

import logging
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, TypedDict

from rich.console import Console
from rich.logging import RichHandler
from rich.markup import escape
from rich.theme import Theme
from typing_extensions import Unpack

if TYPE_CHECKING:
    from rich.progress import Progress
    from rich.status import Status

# Custom theme for RadioSim
RADIOSIM_THEME = Theme(
    {
        "info": "cyan",
        "warning": "yellow",
        "error": "bold red",
        "success": "bold green",
        "highlight": "bold magenta",
        "dim": "dim white",
    }
)

# Global console instance
console = Console(theme=RADIOSIM_THEME)


def setup_logging(
    level: int = logging.INFO,
    log_file: str | None = None,
    format_string: str | None = None,
    rich_tracebacks: bool = True,
) -> logging.Logger:
    """
    Set up logging configuration for RadioSim with rich console output.

    Args:
        level: Logging level (default: logging.INFO)
        log_file: Optional file path to write logs to
        format_string: Optional custom format string (for file handler)
        rich_tracebacks: Enable rich tracebacks for exceptions

    Returns:
        Configured logger instance
    """
    # Get root logger for radiosim
    logger = logging.getLogger("radiosim")
    logger.setLevel(level)

    # Remove existing handlers to avoid duplicates
    logger.handlers = []

    # Rich console handler with beautiful formatting. markup=False: logged
    # messages are literal text, so bracketed content (e.g. model-name lists)
    # is never parsed as Rich markup.
    rich_handler = RichHandler(
        console=console,
        show_time=True,
        show_path=False,
        rich_tracebacks=rich_tracebacks,
        tracebacks_show_locals=False,
        markup=False,
    )
    rich_handler.setLevel(level)
    logger.addHandler(rich_handler)

    # File handler (optional) - uses plain format for log files
    if log_file:
        if format_string is None:
            format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

        file_formatter = logging.Formatter(format_string)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance for a specific module.

    Args:
        name: Module name (e.g., "radiosim.core.visibility")

    Returns:
        Logger instance
    """
    return logging.getLogger(name)


# Default logger instance
logger = get_logger("radiosim")


# =============================================================================
# Rich Console Utilities
# =============================================================================


def print_header(title: str, subtitle: str | None = None) -> None:
    """Print a styled header panel."""
    from rich.panel import Panel
    from rich.text import Text

    content = Text(title, style="bold cyan")
    if subtitle:
        _ = content.append(f"\n{subtitle}", style="dim")

    console.print(Panel(content, border_style="cyan", padding=(0, 2)))


def print_success(message: str) -> None:
    """Print a success message with checkmark.

    ``message`` is rendered literally: Rich markup is escaped, so bracketed
    text (e.g. ``[gsm2008]``) prints as-is. Only the glyph prefix is styled.
    """
    console.print(f"[success]✓[/success] {escape(message)}", highlight=False)


def print_error(message: str) -> None:
    """Print an error message with X mark.

    ``message`` is rendered literally: Rich markup is escaped, so bracketed
    text (e.g. ``[gsm2008]``) prints as-is. Only the glyph prefix is styled.
    """
    console.print(f"[error]✗[/error] {escape(message)}", highlight=False)


def print_warning(message: str) -> None:
    """Print a warning message.

    ``message`` is rendered literally: Rich markup is escaped, so bracketed
    text (e.g. ``[gsm2008]``) prints as-is. Only the glyph prefix is styled.
    """
    console.print(f"[warning]⚠[/warning] {escape(message)}", highlight=False)


def print_info(message: str) -> None:
    """Print an info message.

    ``message`` is rendered literally: Rich markup is escaped, so bracketed
    text (e.g. ``[gsm2008]``) prints as-is. Only the glyph prefix is styled.
    """
    console.print(f"[info]ℹ[/info] {escape(message)}", highlight=False)


def print_table(
    title: str, data: Mapping[str, object], title_style: str = "bold cyan"
) -> None:
    """Print a formatted table from a dictionary.

    Keys and values are shown as plain text, never parsed as Rich markup: a
    value such as the Dask backend name ``dask-cpu[whole_array]`` would
    otherwise lose its bracketed part as an unknown style tag.
    """
    from rich.table import Table
    from rich.text import Text

    table = Table(title=title, title_style=title_style, show_header=False)
    table.add_column("Key", style="dim")
    table.add_column("Value", style="white")

    for key, value in data.items():
        table.add_row(Text(str(key)), Text(str(value)))

    console.print(table)


class _ProgressOptions(TypedDict, total=False):
    """The keywords :func:`get_progress` passes on to ``rich.progress.Progress``
    (every one except ``console``, which it sets itself)."""

    auto_refresh: bool
    refresh_per_second: float
    speed_estimate_period: float
    transient: bool
    redirect_stdout: bool
    redirect_stderr: bool
    get_time: Callable[[], float] | None
    disable: bool
    expand: bool


def get_progress(**kwargs: Unpack[_ProgressOptions]) -> "Progress":
    """
    Get a rich Progress instance for tracking long operations.

    Usage::

        with get_progress() as progress:
            task = progress.add_task("Processing...", total=100)
            for i in range(100):
                progress.update(task, advance=1)

    Returns:
        Progress context manager
    """
    from rich.progress import (
        BarColumn,
        Progress,
        SpinnerColumn,
        TaskProgressColumn,
        TextColumn,
        TimeRemainingColumn,
    )

    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        console=console,
        **kwargs,
    )


def status(message: str) -> "Status":
    """
    Get a rich Status context manager for showing a spinner.

    Usage:
        with status("Loading data..."):
            load_data()

    Returns:
        Status context manager
    """
    return console.status(message, spinner="dots")
