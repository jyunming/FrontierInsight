"""Only FI's own pages may change anything through the web server.

``fi --serve`` has no login: it listens on this machine and trusts who can reach it. A page of another site, open in the
same browser, can reach it too: it may send a POST here without being able to read the answer, and one that starts a study
names the service the study calls and the variable its key is read from. Two checks close that, for every route at once:

- a request that changes something and names the page it comes from (``Origin``, which every browser sends with one) must
  come from a page of this server; a program that is no browser (``curl``, the VS Code extension) sends no such header;
- the address asked for (``Host``) must be this machine by number, by ``localhost``, by its own name or by the name the
  server was started with. A page whose own name was pointed at this machine is otherwise "of this server".
"""
from __future__ import annotations

import ipaddress
import socket
from collections.abc import Iterable
from urllib.parse import urlsplit

from starlette.responses import JSONResponse

_READ_ONLY = frozenset({"GET", "HEAD", "OPTIONS"})


def own_names(host: str) -> frozenset[str]:
    """The names this server answers to beside a number and ``localhost``: the machine's own and the one it was started with."""
    name = socket.gethostname().lower()
    return frozenset(n for n in (host.lower().strip("[]"), name, f"{name}.local", socket.getfqdn().lower()) if n)


def _name_of(host_header: str) -> str:
    try:
        return (urlsplit("//" + host_header).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def _is_this_machine(host_header: str, names: Iterable[str]) -> bool:
    name = _name_of(host_header)
    if name == "localhost" or name.endswith(".localhost") or name in names:
        return True
    try:
        ipaddress.ip_address(name.partition("%")[0])
    except ValueError:
        return False
    return True


class SameOriginOnly:
    """The two checks, before any route runs. ``names`` (:func:`own_names`) is ``None`` for an app no server was started
    for, whose address is then not checked."""

    def __init__(self, app, names: frozenset[str] | None = None) -> None:
        self.app, self.names = app, names

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = {k.lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}
        host, origin = headers.get(b"host", ""), headers.get(b"origin")
        why = ""
        if self.names is not None and not _is_this_machine(host, self.names):
            why = ("This address is not one Frontier Insight answers to. Open it by the address it printed when it started, "
                   "for example http://127.0.0.1:8765.")
        elif origin is not None and (scope["type"] == "websocket" or scope["method"] not in _READ_ONLY) and (
                not host or urlsplit(origin).netloc.lower() != host.lower()):
            why = "Refused: this request came from a page of another site, not from Frontier Insight's own page."
        if not why:
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            await JSONResponse({"detail": why}, status_code=403)(scope, receive, send)
