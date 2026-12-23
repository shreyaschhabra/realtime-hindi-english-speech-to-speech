"""Process-local DNS fallback: when the system resolver fails (for example a stale Tailscale DNS entry), ask 8.8.8.8 directly. Used by putting this folder on PYTHONPATH.
It changes nothing on the machine; it only affects the Python process that loads it."""
import random
import socket
import struct

_real = socket.getaddrinfo
_cache: dict[str, list[str]] = {}


def _query(host: str, server: str = "8.8.8.8", timeout: float = 4.0) -> list[str]:
    tid = random.randrange(65536)
    q = struct.pack(">HHHHHH", tid, 0x0100, 1, 0, 0, 0) + b"".join(bytes([len(p)]) + p.encode() for p in host.split(".")) + b"\x00" + struct.pack(">HH", 1, 1)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(timeout)
    try:
        s.sendto(q, (server, 53))
        data, _ = s.recvfrom(2048)
    finally:
        s.close()
    if struct.unpack(">H", data[:2])[0] != tid:
        return []
    an = struct.unpack(">H", data[6:8])[0]
    i = 12
    while data[i] != 0:
        i += data[i] + 1
    i += 5
    out = []
    for _ in range(an):
        i = i + 2 if data[i] & 0xC0 == 0xC0 else i
        typ, _cls, _ttl, rdlen = struct.unpack(">HHIH", data[i:i + 10])
        i += 10
        if typ == 1 and rdlen == 4:
            out.append(".".join(str(b) for b in data[i:i + 4]))
        i += rdlen
    return out


def getaddrinfo(host, port, family=0, *args, **kwargs):
    """IPv4 only (this network has no IPv6 route); if the system resolver fails, ask 8.8.8.8."""
    if family in (0, socket.AF_UNSPEC):
        family = socket.AF_INET
    try:
        return _real(host, port, family, *args, **kwargs)
    except socket.gaierror:
        if not isinstance(host, str) or host.replace(".", "").isdigit():
            raise
        ips = _cache.get(host) or _query(host)
        if not ips:
            raise
        _cache[host] = ips
        return _real(ips[0], port, family, *args, **kwargs)


socket.getaddrinfo = getaddrinfo
