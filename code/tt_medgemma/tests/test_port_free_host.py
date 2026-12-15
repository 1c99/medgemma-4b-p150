"""packaging/port_free.py, the "is a server already on this port" probe of the smoke and speed scripts: it must
refuse a listening port and accept one that only holds TIME_WAIT sockets of a server that just stopped (on the p150
the accurate speed run after the fast one was refused with exit 98 that way)."""

import socket
import subprocess
import sys
from pathlib import Path

PROBE = Path(__file__).resolve().parents[3] / "packaging" / "port_free.py"


def probe(port: int) -> int:
    return subprocess.run([sys.executable, str(PROBE), str(port)]).returncode


def test_a_listening_port_is_refused():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen()
    try:
        assert probe(srv.getsockname()[1]) != 0
    finally:
        srv.close()


def test_a_port_left_in_time_wait_by_a_stopped_server_is_free():
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen()
    port = srv.getsockname()[1]
    client = socket.create_connection(("127.0.0.1", port))
    conn, _ = srv.accept()
    conn.close()  # the server side closes first, as uvicorn does, so the TIME_WAIT sits on the server port
    client.recv(1)
    client.close()
    srv.close()
    assert probe(port) == 0
