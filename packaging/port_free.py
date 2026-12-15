"""Exit 0 when nothing listens on 127.0.0.1:<port>. SO_REUSEADDR, as uvicorn binds, so the TIME_WAIT sockets a server
that just stopped leaves behind do not count; a listening socket still refuses the bind on Linux and macOS."""
import socket
import sys

s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    s.bind(("127.0.0.1", int(sys.argv[1])))
except OSError:
    sys.exit(1)
