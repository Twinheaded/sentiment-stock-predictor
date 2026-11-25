"""Blocks the outside network. Used by the test suite only (P4, PHI-174).

``tests/conftest.py`` calls ``block()`` in the test process, and puts this
folder on ``PYTHONPATH``. Python imports a module named ``sitecustomize``
automatically when it starts, so every Python program a test starts (for
example ``main.py train-models``) is blocked too.

Connections to this machine itself (the loopback address) are allowed: some
libraries use them internally. Everything else raises ``OSError`` with
"network blocked", so a test that reaches for the network fails loudly
instead of passing only when the internet happens to be up.
"""
import socket

LOOPBACK_NAMES = {"localhost", "127.0.0.1", "::1", "", None}
MESSAGE = "network blocked by the test suite (tests/netguard): tried to reach {!r}"

_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_getaddrinfo = socket.getaddrinfo


def _is_loopback(host):
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if host in LOOPBACK_NAMES:
        return True
    return isinstance(host, str) and host.startswith("127.")


def _host_of(address):
    if isinstance(address, tuple) and address:
        return address[0]
    return address          # a unix socket path, or something local


def _connect(self, address):
    host = _host_of(address)
    if isinstance(address, tuple) and not _is_loopback(host):
        raise OSError(MESSAGE.format(host))
    return _real_connect(self, address)


def _connect_ex(self, address):
    host = _host_of(address)
    if isinstance(address, tuple) and not _is_loopback(host):
        raise OSError(MESSAGE.format(host))
    return _real_connect_ex(self, address)


def _getaddrinfo(host, *args, **kwargs):
    if not _is_loopback(host):
        raise OSError(MESSAGE.format(host))
    return _real_getaddrinfo(host, *args, **kwargs)


def block():
    socket.socket.connect = _connect
    socket.socket.connect_ex = _connect_ex
    socket.getaddrinfo = _getaddrinfo


block()
