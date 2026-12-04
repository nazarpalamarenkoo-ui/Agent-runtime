import socket
import sys

def create_exclusive_loopback_socket(
    host: str = "127.0.0.1",
    port: int = 0,
    backlog: int = 128,
) -> tuple[socket.socket, int]:
    """Creates a loopback TCP socket with SO_EXCLUSIVEADDRUSE on Windows and SO_REUSEADDR on POSIX."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if sys.platform == "win32":
            excl_flag = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
            if excl_flag is not None:
                sock.setsockopt(socket.SOL_SOCKET, excl_flag, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        sock.bind((host, port))
        sock.listen(backlog)
        sock.setblocking(False)
        bound_port = int(sock.getsockname()[1])
        return sock, bound_port
    except BaseException:
        sock.close()
        raise
    