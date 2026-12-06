"""Configure stdlib logging once per process.

Two sinks:
* console at INFO (override with MAIA_LOG_LEVEL=DEBUG): the operational narrative
* rotating file at DEBUG in LOG_DIR/<name>.log (2 MB x 5): the full record

Every line carries [<client ip>] when emitted inside a Flask request, [-] otherwise.
Modules just do `logger = logging.getLogger(__name__)`.
"""

import logging
import os
from logging.handlers import RotatingFileHandler

from maia import settings

_FORMAT = "%(asctime)s %(levelname)-7s [%(client_ip)s] %(name)s: %(message)s"


class _ClientFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        ip = "-"
        try:
            from flask import has_request_context, request

            if has_request_context():
                ip = request.remote_addr or "-"
        except ImportError:
            pass
        record.client_ip = ip
        return True


def setup_logging(name: str = "app") -> None:
    root = logging.getLogger()
    if getattr(root, "_maia_configured", False):
        return
    root.setLevel(logging.DEBUG)
    fmt = logging.Formatter(_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
    client = _ClientFilter()

    console = logging.StreamHandler()
    console.setLevel(os.environ.get("MAIA_LOG_LEVEL", "INFO").upper())
    console.setFormatter(fmt)
    console.addFilter(client)
    root.addHandler(console)

    settings.LOG_DIR.mkdir(parents=True, exist_ok=True)
    file = RotatingFileHandler(settings.LOG_DIR / f"{name}.log", maxBytes=2_000_000, backupCount=5,
                               encoding="utf-8")
    file.setLevel(logging.DEBUG)
    file.setFormatter(fmt)
    file.addFilter(client)
    root.addHandler(file)

    # Third-party noise
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    for noisy in ("urllib3", "numexpr", "matplotlib", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    root._maia_configured = True  # type: ignore[attr-defined]
