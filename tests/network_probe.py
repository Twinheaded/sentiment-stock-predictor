"""A test that reaches for the network, on purpose. It must FAIL.

This file's name doesn't start with ``test_``, so pytest doesn't collect it
in a normal run. ``tests/test_p4_reproduce.py`` runs it by name and checks
that the suite's network guard makes it fail.
"""
import socket


def test_this_reaches_for_the_network_and_must_fail():
    # 192.0.2.1 is an address reserved for documentation; nothing answers it.
    socket.create_connection(("192.0.2.1", 80), timeout=1)
