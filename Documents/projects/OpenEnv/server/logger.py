import logging
import os
import sys

def setup_logger(name: str = "openenv") -> logging.Logger:
    """
    Setup a central logger for the OpenEnv Code Review Environment.
    Reads LOG_LEVEL from environment variables (default: INFO).
    Formats logs with timestamps and severity for Docker/Fluentd parsing.
    """
    logger = logging.getLogger(name)
    
    # Avoid adding duplicate handlers if setup is called multiple times
    if logger.handlers:
        return logger

    # Log level from environment
    level_str = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_str, logging.INFO)
    logger.setLevel(level)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)

    # Standard format: [YYYY-MM-DD HH:MM:SS] [LEVEL] [logger_name] message
    formatter = logging.Formatter(
        '[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger

# Create global default logger
logger = setup_logger()
