"""
Shared local-server security helpers for the CORTEX Observatory (:8765) and the
Real-Time PyTorch Hook Server (:8766).

Covers:
  * DNS-rebinding defense   : strict `Host` header pinning to loopback names + the bound port.
  * CSRF / cross-origin     : strict `Origin` pinning to this server's own loopback origins
                              (plus explicit opt-in extras via `CORTEX_TRUSTED_ORIGINS`).
  * Static file allowlist   : only genuine web-UI assets are served from the repo root;
                              dotfiles, `.git`, checkpoints, cartridges, source code, envs → denied.
  * SSRF guard              : validation of user-supplied BYOK / local backend `base_url`s.

Pure stdlib; no third-party dependencies.
"""
from __future__ import annotations

import ipaddress
import os
import posixpath
import socket
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

LOOPBACK_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1"})


# =============================================================================
# Host / Origin pinning
# =============================================================================

def parse_host_header(host: str) -> tuple[str, int | None] | None:
    """Parse an HTTP `Host` header value into (lowercase hostname without brackets, port|None)."""
    host = (host or "").strip().lower()
    if not host or any(c in host for c in "/\\@ \t?#"):
        return None
    if host.startswith("["):
        end = host.find("]")
        if end < 0:
            return None
        name = host[1:end]
        rest = host[end + 1:]
        if rest and not rest.startswith(":"):
            return None
        port_s = rest[1:] if rest else ""
    else:
        if host.count(":") > 1:
            return None  # bare (unbracketed) IPv6 is not a valid Host header
        name, _, port_s = host.partition(":")
    port: int | None = None
    if port_s:
        if not port_s.isdigit():
            return None
        port = int(port_s)
        if not 0 < port < 65536:
            return None
    if not name:
        return None
    return name, port


def _allowed_hostnames(bound_host: str | None) -> set[str]:
    names = set(LOOPBACK_HOSTNAMES)
    bh = (bound_host or "").strip().lower().strip("[]")
    if bh and bh not in ("0.0.0.0", "::", ""):
        names.add(bh)
    return names


def is_trusted_host(host_header: str | None, server_port: int, *, bound_host: str | None = None) -> bool:
    """True iff `Host` names a loopback host (or the explicit bound host) AND this server's port."""
    parsed = parse_host_header(host_header or "")
    if parsed is None:
        return False
    name, port = parsed
    if name not in _allowed_hostnames(bound_host):
        return False
    effective_port = port if port is not None else 80
    return effective_port == int(server_port)


def _origin_host_literal(name: str) -> str:
    return f"[{name}]" if ":" in name else name


def trusted_origins(
    server_port: int,
    *,
    extra_ports: Iterable[int] = (),
    bound_host: str | None = None,
) -> frozenset[str]:
    """Exact browser origins allowed to call this server (own port + explicit extra ports + env extras)."""
    ports = {int(server_port), *(int(p) for p in extra_ports)}
    out: set[str] = set()
    for name in _allowed_hostnames(bound_host):
        for p in ports:
            lit = _origin_host_literal(name)
            out.add(f"http://{lit}:{p}")
            if p == 80:
                out.add(f"http://{lit}")
    for extra in os.environ.get("CORTEX_TRUSTED_ORIGINS", "").split(","):
        extra = extra.strip().lower().rstrip("/")
        if extra:
            out.add(extra)
    return frozenset(out)


def is_trusted_origin(
    origin: str | None,
    server_port: int,
    *,
    extra_ports: Iterable[int] = (),
    bound_host: str | None = None,
) -> bool:
    """Absent Origin → trusted (non-browser client / same-origin GET); `null` or foreign origin → rejected."""
    o = (origin or "").strip().lower().rstrip("/")
    if not o:
        return True
    if o == "null":
        return False
    return o in trusted_origins(server_port, extra_ports=extra_ports, bound_host=bound_host)


def is_trusted_local_request(
    headers: Mapping[str, str] | Any,
    server_port: int,
    *,
    extra_origin_ports: Iterable[int] = (),
    bound_host: str | None = None,
) -> bool:
    """Combined DNS-rebinding (Host) + cross-origin (Origin) + Fetch-Metadata gate."""
    if not is_trusted_host(headers.get("Host"), server_port, bound_host=bound_host):
        return False
    if not is_trusted_origin(
        headers.get("Origin"), server_port, extra_ports=extra_origin_ports, bound_host=bound_host
    ):
        return False
    # Fetch Metadata: browsers mark cross-site subresource/fetch requests explicitly. Top-level
    # navigations (e.g. clicking a bookmark/link to the Observatory) remain allowed.
    sfs = (headers.get("Sec-Fetch-Site") or "").strip().lower()
    mode = (headers.get("Sec-Fetch-Mode") or "").strip().lower()
    if sfs == "cross-site" and mode != "navigate":
        return False
    return True


# =============================================================================
# Static web-asset allowlist
# =============================================================================

# Root-level files that the UI genuinely needs.
STATIC_ROOT_FILES = frozenset({"index.html", "atlas.html", "favicon.ico", "reference-concept.jpeg"})

_WEB_EXTS = frozenset({
    ".html", ".htm", ".css", ".js", ".mjs", ".map", ".svg", ".png", ".jpg", ".jpeg",
    ".gif", ".webp", ".ico", ".avif", ".woff", ".woff2", ".ttf", ".otf", ".json",
    ".txt", ".md", ".pdf", ".mp4", ".webm",
})

# Directory prefix -> allowed file extensions.
STATIC_DIR_RULES: dict[str, frozenset[str]] = {
    "css": _WEB_EXTS,
    "js": _WEB_EXTS,
    "assets": _WEB_EXTS,
    "docs": _WEB_EXTS,
    "paper": _WEB_EXTS,
    # Static-hosting fallbacks used by js/cortex-ac.js (`fetchJsonWithFallback`): JSON receipts only.
    "data": frozenset({".json"}),
    "evidence": frozenset({".json"}),
}

_DENY_SEGMENTS = frozenset({
    "__pycache__", "node_modules", "cartridges", "models_forged", "server", "scripts",
    "cortex_lab", "tests", "experiments",
})


def resolve_static_path(url_path: str, repo_root: Path) -> Path | None:
    """
    Map a request URL path onto an allow-listed static file inside `repo_root`.
    Returns the absolute file Path, or None if the request must be denied (→ 404).
    """
    raw = urllib.parse.urlsplit(url_path or "/").path
    try:
        decoded = urllib.parse.unquote(raw, errors="strict")
    except UnicodeDecodeError:
        return None
    if "\x00" in decoded or "\\" in decoded:
        return None
    norm = posixpath.normpath("/" + decoded.lstrip("/"))
    rel = norm.lstrip("/")
    if rel in ("", "."):
        rel = "index.html"
    elif decoded.endswith("/"):
        rel = rel + "/index.html"
    parts = [p for p in rel.split("/") if p]
    if not parts or any(p.startswith(".") or p in ("..",) for p in parts):
        return None
    if any(p.lower() in _DENY_SEGMENTS for p in parts):
        return None
    if len(parts) == 1:
        if parts[0] not in STATIC_ROOT_FILES:
            return None
    else:
        exts = STATIC_DIR_RULES.get(parts[0])
        if exts is None:
            return None
        if posixpath.splitext(parts[-1])[1].lower() not in exts:
            return None
    root = Path(repo_root).resolve()
    cand = (root / Path(*parts)).resolve()
    try:
        cand.relative_to(root)
    except ValueError:
        return None
    if not cand.is_file():
        return None
    return cand


# =============================================================================
# SSRF guard for user-supplied outbound base URLs
# =============================================================================

def _ip_is_forbidden(ip: ipaddress._BaseAddress) -> str | None:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    # Python's stdlib marks ::1 as both is_loopback and is_reserved (inside 0000::/8).
    # Loopback is explicitly allowed for local backends (Ollama / LM Studio / vLLM / hook server).
    if ip.is_loopback:
        return None
    if ip.is_link_local:
        return "link-local / cloud-metadata address"
    if ip.is_multicast:
        return "multicast address"
    if ip.is_unspecified:
        return "unspecified address"
    if ip.is_reserved:
        return "reserved address"
    if isinstance(ip, ipaddress.IPv6Address) and ip in ipaddress.ip_network("fc00::/7"):
        return "IPv6 unique-local address (fc00::/7, incl. fd00::/8 metadata)"
    if isinstance(ip, ipaddress.IPv4Address) and ip in ipaddress.ip_network("100.100.100.200/32"):
        return "cloud metadata address"
    return None


def _default_resolver(host: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    return sorted({str(i[4][0]) for i in infos})


def validate_outbound_base_url(
    url: str,
    *,
    resolve: bool = True,
    resolver: Callable[[str, int], list[str]] | None = None,
) -> str:
    """
    Validate a user-supplied API `base_url`. Returns the normalized URL (no trailing slash) or
    raises ValueError.

    Rules:
      * scheme must be http or https (file://, gopher://, ftp://, data: ... rejected)
      * no embedded credentials, no fragments
      * loopback hosts (127.0.0.0/8, ::1, localhost) may use plain http (Ollama / LM Studio / vLLM)
      * every non-loopback host MUST use https
      * link-local (169.254.0.0/16, fe80::/10), IPv6 ULA (fc00::/7 incl. fd00::/8), multicast,
        unspecified, reserved and known metadata addresses are rejected — both for literal IPs and
        (when `resolve=True`) for every address the hostname resolves to.
    """
    u = (url or "").strip()
    if not u:
        return ""
    if any(ord(c) < 0x21 for c in u):
        raise ValueError("base_url contains whitespace/control characters")
    parts = urllib.parse.urlsplit(u)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"base_url scheme must be http or https (got '{scheme or 'none'}')")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise ValueError("base_url must not embed credentials")
    if parts.fragment:
        raise ValueError("base_url must not contain a fragment")
    host = (parts.hostname or "").strip().lower()
    if not host:
        raise ValueError("base_url must include a hostname")
    try:
        port = parts.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise ValueError(f"base_url has an invalid port: {exc}") from None

    literal_ip: ipaddress._BaseAddress | None
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None
    if literal_ip is None:
        # Reject numeric-ish obfuscations (e.g. 2852039166, 0xa9fea9fe, 0251.0376.0251.0376).
        if host.replace(".", "").isdigit() or host.startswith("0x"):
            raise ValueError("base_url uses an obfuscated numeric host")

    is_loopback_name = host == "localhost" or host.endswith(".localhost")
    addrs: list[ipaddress._BaseAddress] = []
    if literal_ip is not None:
        addrs = [literal_ip]
    elif is_loopback_name:
        addrs = [ipaddress.ip_address("127.0.0.1")]
    elif resolve:
        try:
            resolved = (resolver or _default_resolver)(host, port)
        except (socket.gaierror, OSError, UnicodeError):
            resolved = []
        for a in resolved:
            try:
                addrs.append(ipaddress.ip_address(a.split("%", 1)[0]))
            except ValueError:
                continue

    for ip in addrs:
        why = _ip_is_forbidden(ip)
        if why:
            raise ValueError(f"base_url host resolves to a forbidden {why}: {ip}")

    all_loopback = bool(addrs) and all(
        (ip.ipv4_mapped if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped else ip).is_loopback
        for ip in addrs
    )
    is_loopback = is_loopback_name or all_loopback
    if scheme == "http" and not is_loopback:
        raise ValueError("base_url must use https for non-loopback hosts")
    return u.rstrip("/")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse to follow redirects so a validated endpoint cannot bounce credentials elsewhere."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise urllib.error.HTTPError(req.full_url, code, f"Redirect blocked (SSRF guard) -> {newurl}", headers, fp)


NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler)
