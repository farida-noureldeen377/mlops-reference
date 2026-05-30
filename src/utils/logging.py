import logging
import sys

from pythonjsonlogger import jsonlogger

_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"
_CONFIGURED_ATTR = "_mlops_configured"


def configure_logging() -> None:
    root = logging.getLogger()
    if getattr(root, _CONFIGURED_ATTR, False):
        return

    handler = logging.StreamHandler(stream=sys.stdout)
    formatter = jsonlogger.JsonFormatter(_LOG_FORMAT)
    handler.setFormatter(formatter)

    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)

    setattr(root, _CONFIGURED_ATTR, True)


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(name)
