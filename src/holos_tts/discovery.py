"""Announce the Wyoming server to the Home Assistant Supervisor."""

from __future__ import annotations

import asyncio
import http.client
import json
import logging
import os
import socket
import urllib.request

from .constants import PROGRAM_NAME

LOG = logging.getLogger(PROGRAM_NAME)

SUPERVISOR_URL = "http://supervisor"
TIMEOUT_SECONDS = 10


def _post(url: str, token: str, body: bytes) -> None:
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")  # noqa: S310 - a fixed http URL
    # the Supervisor is on the container network, so the token must not go to a proxy
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=TIMEOUT_SECONDS):
        pass


async def announce_wyoming(port: int) -> None:
    """Offer the Wyoming server to Home Assistant. Do nothing without SUPERVISOR_TOKEN, and never raise."""
    token = os.environ.get("SUPERVISOR_TOKEN", "")
    if not token:
        return

    failure = "Failed to announce the Wyoming server to the Supervisor: %s"
    try:
        uri = f"tcp://{socket.gethostname()}:{port}"
        body = json.dumps({"service": "wyoming", "config": {"uri": uri}}).encode()
        await asyncio.to_thread(_post, f"{SUPERVISOR_URL}/discovery", token, body)
    except (OSError, http.client.HTTPException) as e:
        LOG.warning(failure, e)
    except Exception as e:  # noqa: BLE001 - a failed announcement must not stop the server
        # the text of a header error holds the token, so only the type goes into the log
        LOG.warning(failure, type(e).__name__)
    else:
        LOG.info("Announced the Wyoming server %s to the Supervisor", uri)
