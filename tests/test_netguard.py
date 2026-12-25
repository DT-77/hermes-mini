"""The agent must not become a way into the network it runs in."""

import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hermes_mini import netguard
from hermes_mini.netguard import Blocked, FetchError, fetch, is_public


@pytest.mark.parametrize("address", [
    "127.0.0.1", "127.8.8.8", "0.0.0.0", "10.0.0.5", "172.16.0.1", "192.168.1.1",
    "169.254.169.254",        # where cloud servers keep their passwords
    "100.64.0.1",             # shared by internet providers
    "224.0.0.1", "255.255.255.255",
    "::1", "::", "fe80::1", "fe80::1%eth0", "fc00::1", "ff02::1",
    "::ffff:127.0.0.1", "::ffff:192.168.1.1",  # IPv4 addresses dressed up as IPv6
    "64:ff9b::7f00:1", "64:ff9b::a00:1", "2002:7f00:1::", "2001:0:7f00:1::",
])
def test_private_addresses(address):
    assert not is_public(address)


@pytest.mark.parametrize("address", ["1.1.1.1", "8.8.8.8", "2606:4700:4700::1111", "::ffff:8.8.8.8", "64:ff9b::808:808"])
def test_public_addresses(address):
    assert is_public(address)


class Site(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.seen.append((self.path, self.headers["Host"]))
        if self.path.startswith("/to?"):
            self.send_response(302)
            self.send_header("Location", self.path[4:])
            self.end_headers()
        elif self.path == "/slow":
            self.send_response(200)
            self.end_headers()
            for _ in range(20):
                time.sleep(0.1)
                self.wfile.write(b".")
        else:
            body = b"caf\xe9 " * 100
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=latin-1")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture()
def site():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Site)
    server.daemon_threads = True
    server.seen = []
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    server.url = f"http://127.0.0.1:{server.server_port}"
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture()
def pretend_public(monkeypatch):
    """Lets a test treat 127.0.0.1 as a public address. Every other rule stays."""
    monkeypatch.setattr(netguard, "is_public", lambda a: a == "127.0.0.1" or is_public(a))


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "2130706433", "0x7F000001", "127.1", "127.0.0.01", "0177.0.0.1"])
def test_this_computer_is_blocked_however_it_is_written(site, host):
    with pytest.raises(Blocked):
        fetch(f"http://{host}:{site.server_port}/")
    assert site.seen == []


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.com/", "http://", "http://user:pass@example.com/", "http://example.com:abc/", "gopher://x"])
def test_other_kinds_of_address_are_refused(url):
    with pytest.raises(Blocked):
        fetch(url)


def test_a_page_is_read(site, pretend_public):
    page = fetch(site.url + "/a page?q=1 2")
    assert (page.status, page.text[:5], page.truncated) == (200, "café ", False)
    assert site.seen == [("/a%20page?q=1%202", f"127.0.0.1:{site.server_port}")]


def test_a_long_page_is_cut_short(site, pretend_public):
    page = fetch(site.url, max_bytes=10)
    assert page.truncated and len(page.text) == 10


def test_a_redirect_into_the_private_network_is_blocked(site, pretend_public):
    for target in ("http://127.0.0.2/", "http://192.168.1.1/", "http://169.254.169.254/latest/", "file:///etc/passwd"):
        with pytest.raises(Blocked):
            fetch(f"{site.url}/to?{target}")
    assert fetch(f"{site.url}/to?/fine").status == 200


def test_endless_redirects_stop(site, pretend_public):
    with pytest.raises(FetchError):
        fetch(f"{site.url}/to?/to?/to?/to?/to?/to?/to?/to?/fine", max_redirects=3)


def test_a_slow_page_does_not_hold_the_agent_up(site, pretend_public):
    started = time.monotonic()
    with pytest.raises(FetchError):
        fetch(site.url + "/slow", timeout=0.5)
    assert time.monotonic() - started < 1.5


def test_one_private_answer_is_enough_to_block(monkeypatch):
    answers = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, 80)) for a in ("93.184.215.14", "127.0.0.1")]
    monkeypatch.setattr(netguard.socket, "getaddrinfo", lambda *a, **k: answers)
    with pytest.raises(Blocked):
        fetch("http://example.com/")


def test_it_connects_to_the_address_it_checked(monkeypatch):
    """A name can point somewhere harmless for the check and somewhere private a moment later."""
    lookups, connected = iter(["93.184.215.14", "127.0.0.1"]), []
    monkeypatch.setattr(netguard.socket, "getaddrinfo",
                        lambda host, port, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (next(lookups), port))])

    def connect(address, timeout):
        connected.append(address)
        raise OSError("stop here")

    monkeypatch.setattr(netguard.socket, "create_connection", connect)
    with pytest.raises(FetchError):
        fetch("http://changes-its-mind.example/")
    assert connected == [("93.184.215.14", 80)]
