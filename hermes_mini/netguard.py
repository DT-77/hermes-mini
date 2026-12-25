"""Opens web pages without letting the agent reach into the private network.

The model picks the address, so the address cannot be trusted. A web page could tell the
model to open http://192.168.1.1/ and the agent would read your router's page for it.
This kind of attack is called server-side request forgery (SSRF).

So every address is looked up first and every answer has to be a public one. The
connection then goes to the exact address that was checked, because a second lookup could
give a different answer. Redirects go through the same steps.
"""

from __future__ import annotations

import http.client
import ipaddress
import re
import socket
import ssl
import time
from dataclasses import dataclass
from urllib.parse import quote, urljoin, urlsplit

import truststore

from . import __version__

REDIRECTS = {301, 302, 303, 307, 308}
# Some IPv6-only networks wrap public IPv4 addresses in this range.
WRAPPED_IPV4 = ipaddress.ip_network("64:ff9b::/96")


class Blocked(Exception):
    """The address is not one the agent may open."""


class FetchError(Exception):
    """The address was allowed, but the page could not be read."""


@dataclass(frozen=True)
class Page:
    url: str
    status: int
    content_type: str
    text: str
    truncated: bool


def is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return is_public(str(ip.ipv4_mapped))
        if ip in WRAPPED_IPV4:
            return is_public(str(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)))
        if ip.sixtofour is not None or ip.teredo is not None:
            return False  # old tunnels that can hide a private address
    return ip.is_global and not ip.is_multicast


def _private_at_sight(host: str) -> bool:
    """Whether the address itself shows that it is private. A name has to be looked up first."""
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return not is_public(host)
    except ValueError:
        return False


def _odd_number(host: str) -> bool:
    """127.0.0.1 can also be written as 127.1, 2130706433 or 0x7f000001. Nobody needs those."""
    last = host.rstrip(".").rsplit(".", 1)[-1]
    if not re.fullmatch(r"[0-9]+|0x[0-9a-f]*", last):
        return False
    try:
        ipaddress.IPv4Address(host)
        return False
    except ValueError:
        return True


def split_url(url: str) -> tuple[str, int, bool, str]:
    """Take an address apart into host, port, whether it is https, and path."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise Blocked("that is not a valid web address") from exc
    if parts.scheme not in {"http", "https"}:
        raise Blocked("only http and https addresses can be opened")
    if not parts.hostname or parts.username or parts.password or _odd_number(parts.hostname):
        raise Blocked("that is not a plain web address")
    if _private_at_sight(parts.hostname):
        raise Blocked(f"{parts.hostname} is on this computer or a private network")
    secure = parts.scheme == "https"
    path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=~-._")
    if parts.query:
        path += "?" + quote(parts.query, safe="/%:@!$&'()*+,;=~-._?")
    return parts.hostname, port or (443 if secure else 80), secure, path


def _lookup(host: str, port: int) -> list[str]:
    try:
        answers = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as exc:
        raise FetchError(f"could not find {host}") from exc
    addresses = list(dict.fromkeys(str(a[4][0]) for a in answers))
    if not addresses or not all(is_public(a) for a in addresses):
        raise Blocked(f"{host} is on this computer or a private network")
    return addresses


def _connect(addresses: list[str], port: int, deadline: float) -> socket.socket:
    last: OSError | None = None
    for address in addresses:
        try:
            return socket.create_connection((address, port), timeout=_left(deadline))
        except OSError as exc:
            last = exc
    raise FetchError(f"could not connect: {last}")


def _left(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise FetchError("the page took too long")
    return left


def _get(url: str, max_bytes: int, deadline: float) -> tuple[Page, str | None]:
    host, port, secure, path = split_url(url)
    sock = _connect(_lookup(host, port), port, deadline)
    connection = http.client.HTTPConnection(host, port)
    if secure:
        connection.default_port = 443  # keeps ":443" out of the Host header
    try:
        if secure:
            # The system's own certificate check. Python's misses some websites on Windows.
            sock = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT).wrap_socket(sock, server_hostname=host)
        connection.sock = sock
        connection.request("GET", path, headers={
            "User-Agent": f"hermes-mini/{__version__}", "Accept": "text/*, */*;q=0.5",
            "Accept-Encoding": "identity", "Connection": "close",
        })
        response = connection.getresponse()
        body = b""
        while len(body) <= max_bytes and not response.isclosed():
            sock.settimeout(_left(deadline))
            chunk = response.read1(min(65_536, max_bytes + 1 - len(body)))
            if not chunk:
                break
            body += chunk
        page = Page(
            url=url,
            status=response.status,
            content_type=response.getheader("Content-Type") or "unknown type",
            text=body[:max_bytes].decode(response.headers.get_content_charset() or "utf-8", "replace"),
            truncated=len(body) > max_bytes,
        )
        return page, response.getheader("Location")
    except (OSError, http.client.HTTPException, LookupError, ValueError) as exc:
        raise FetchError(f"could not read the page: {exc}") from exc
    finally:
        connection.close()
        sock.close()


def fetch(url: str, max_bytes: int = 1_000_000, timeout: float = 30.0, max_redirects: int = 5) -> Page:
    deadline = time.monotonic() + timeout
    for _ in range(max_redirects + 1):
        page, location = _get(url, max_bytes, deadline)
        if page.status not in REDIRECTS or not location:
            return page
        url = urljoin(url, location)
    raise FetchError("the page kept sending the agent somewhere else")
