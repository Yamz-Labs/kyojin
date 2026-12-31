# SPDX-License-Identifier: MIT
"""Which requests of a web page the server answers. A page of any site can send a POST to 127.0.0.1 (a text/plain body needs no CORS preflight), and by
DNS rebinding (its own name, now resolving to this machine) it could read the replies as well. A program (an agent, curl, a proxy's own client) is not
concerned: it sends no Origin.
  POST  a browser always sends Origin. Served: no Origin; an application's scheme (app://, chrome-extension://, vscode-webview://: no site has one);
        a page of this machine (localhost, any port); a page this server served itself, under a name no site can take.
  GET   changes nothing, and a page of another origin cannot read it. A rebound page can, and only Host tells: a name a site can own is refused,
        except for the static page and the model list, which clients behind a tunnel ask for.
Sec-Fetch-Site: browsers send it to https and loopback URLs only and no script can set it. A rebound page is plain http, so "same-origin" is a page
that really came through the user's own https tunnel or proxy.
KYOJIN_ALLOWED_HOSTS = more names (comma separated), * = no check. The listening address plays no part: a container listens on 0.0.0.0 behind a port
published on 127.0.0.1."""
from __future__ import annotations

import ipaddress
from urllib.parse import urlsplit

from kyojin_core import settings

LOCAL_SUFFIXES = (".localhost", ".local", ".internal", ".lan", ".home.arpa")          # not in the public DNS: no site can own such a name
OPEN_GETS = frozenset({"/", "/ui", "/ui/", "/v1/models", "/models"})
UNREADABLE = "."                                                                       # a name that is on no list


def _name(authority: str) -> str:
    """host[:port] -> the host, lower case, without port, brackets and final dot"""
    try:
        return (urlsplit("//" + authority.strip()).hostname or "").rstrip(".")
    except ValueError:
        return UNREADABLE


def _ip(name: str):
    try:
        ip = ipaddress.ip_address(name)
    except ValueError:
        return None
    return getattr(ip, "ipv4_mapped", None) or ip


def _this_machine(name: str) -> bool:
    ip = _ip(name)
    return ip.is_loopback if ip is not None else name == "localhost" or name.endswith(".localhost")


def _not_a_site(name: str) -> bool:
    """an address (rebinding needs a name), a name without a dot (mymac, a compose service), a local suffix, or no Host at all"""
    return name != UNREADABLE and ("." not in name or _ip(name) is not None or name.endswith(LOCAL_SUFFIXES))


def _listed(name: str) -> bool:
    asked = [e.strip() for e in (settings.get("KYOJIN_ALLOWED_HOSTS") or "").split(",") if e.strip()]
    return "*" in asked or name in [_name(e.split("://")[-1].split("/")[0]) for e in asked]


def refusal(post: bool, path: str, headers) -> str | None:
    """the text of the 403, None when the request is served"""
    host, site = headers.get("Host") or "", headers.get("Sec-Fetch-Site")
    if not post:
        name = _name(host)
        if path in OPEN_GETS or site in ("same-origin", "none") or _not_a_site(name) or _listed(name):
            return None
        return _text(f"Host {host!r} is not a local name", name)
    origin = (headers.get("Origin") or "").strip()
    scheme, sep, authority = origin.partition("://")
    if not origin or (sep and scheme.lower() not in ("http", "https")):
        return None
    name = _name(authority) if sep else UNREADABLE                                     # "null": a sandboxed frame, a data: page
    own = authority.lower() == host.strip().lower() and _not_a_site(name)
    if site == "same-origin" or _this_machine(name) or own or _listed(name):
        return None
    return _text(f"a web page of origin {origin!r} may not use this server", name)


def _text(why: str, name: str) -> str:
    if name in ("", UNREADABLE):
        return f"{why}."
    return f"{why}. If you trust it, start the server with KYOJIN_ALLOWED_HOSTS={name}"
