"""
utils/logger.py
---------------
Rich-based structured logger.
"""

import logging
from rich.logging import RichHandler


def get_logger(name: str = "databricks_fe") -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True)],
    )
    return logging.getLogger(name)


logger = get_logger()
