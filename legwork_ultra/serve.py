"""`legwork serve`: the report on localhost, with an Apply button.

A report opened from a file cannot run Python, so the dials in the page can only
reach the race cards through a saved checkpoint and a rebuild. This module does
that round trip on a button press: the page posts the checkpoint text it would
have saved, the server writes it to `checkpoint.csv` and runs the ordinary
build with `--checkpoint`, and the page reloads onto the new plan. The report,
the mobile cue cards and the packing list are all rewritten, exactly as the CLI
would write them.

Nothing about the report changes. The server announces itself by putting one
line of script in the page's `<head>` as it sends it; the file on disk never
contains it and never fetches anything, so it still opens offline from a phone.
Bound to 127.0.0.1 only: this is a local tool, not a website. It also answers
only requests addressed to 127.0.0.1 or localhost on its own port, and
refuses a browser request sent from any other site's page.

Race-agnostic: every build argument is passed through to `cli.main`.
"""
from __future__ import annotations

import argparse
import contextlib
import http.server
import io
import json
import threading
import webbrowser
from pathlib import Path

from . import cli

#: What the page looks for to show its Apply button.
MARKER = "<script>window.LEGWORK_SERVE=true;</script>"

#: The largest checkpoint the server will accept, in bytes. A real one is a few
#: hundred; the cap only stops a runaway post from filling the disk.
MAX_BODY = 64 * 1024


def _option(args: list[str], name: str, default: str) -> str:
    """The value of `--name X` or `--name=X` in a build command line."""
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def _without(args: list[str], name: str) -> list[str]:
    """The command line with one valued option taken out."""
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a == name:
            skip = True
            continue
        if a.startswith(name + "="):
            continue
        out.append(a)
    return out


class Builder:
    """Runs the ordinary build and remembers where it wrote."""

    def __init__(self, build_args: list[str], checkpoint: Path):
        self.checkpoint = checkpoint
        self.base = _without(_without(build_args, "--checkpoint"), "--quiet")
        out = _option(build_args, "--out", "")
        if not out:
            race_arg = _option(build_args, "--race", "")
            race_cfg = cli.find_race(Path(race_arg) if race_arg else None, Path("."))
            out = str(race_cfg.out) if race_cfg and race_cfg.out else cli.DEFAULT_OUT
        self.out = Path(out)
        self.lock = threading.Lock()

    @property
    def mobile(self) -> Path:
        return self.out.with_name(f"{self.out.stem}-mobile.html")

    @property
    def packing(self) -> Path:
        return self.out.with_name(f"{self.out.stem}-packing.csv")

    def build(self) -> str:
        """Build once; return the summary it printed. Raises ValueError with
        the CLI's own message when the build refuses its input."""
        args = list(self.base)
        if self.checkpoint.exists():
            args += ["--checkpoint", str(self.checkpoint)]
        buf = io.StringIO()
        with self.lock, contextlib.redirect_stdout(buf):
            try:
                cli.main(args)
            except SystemExit as err:
                if err.code not in (None, 0):
                    raise ValueError(str(err.code)) from None
        return buf.getvalue()

    def apply(self, text: str) -> str:
        """Write the page's checkpoint and rebuild from it. On a refusal the
        previous checkpoint is put back, so a bad press cannot strand the next
        build."""
        before = (self.checkpoint.read_text(encoding="utf-8")
                  if self.checkpoint.exists() else None)
        self.checkpoint.write_text(text, encoding="utf-8")
        try:
            return self.build()
        except ValueError:
            if before is None:
                self.checkpoint.unlink()
            else:
                self.checkpoint.write_text(before, encoding="utf-8")
            raise


def handler(builder: Builder):
    """A request handler bound to one builder."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, kind: str,
                  name: str | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if name:
                self.send_header("Content-Disposition",
                                 f'attachment; filename="{name}"')
            self.end_headers()
            self.wfile.write(body)

        def _file(self, path: Path, kind: str, inject: bool = False,
                  name: str | None = None) -> None:
            if not path.exists():
                self._send(404, b"not built", "text/plain")
                return
            body = path.read_bytes()
            if inject:
                body = body.replace(b"<head>", b"<head>" + MARKER.encode(), 1)
            self._send(200, body, kind, name)

        def _from_here(self) -> bool:
            """Whether the request names this server and, when a browser says
            which page sent it, comes from this server's own page.

            Binding to 127.0.0.1 keeps out other machines, not other sites:
            any page open in the browser can post here, and a name re-pointed
            at 127.0.0.1 can read the reply. A request with no Origin is not
            a browser's cross-site one, so it passes on the Host alone.
            """
            port = self.server.server_address[1]
            here = {"127.0.0.1:{}".format(port), "localhost:{}".format(port)}
            if (self.headers.get("Host") or "").lower() not in here:
                return False
            origin = self.headers.get("Origin")
            return origin is None or origin.lower() in {"http://" + h for h in here}

        def do_GET(self):  # noqa: N802 -- the stdlib's spelling
            if not self._from_here():
                self._send(403, b"not from this machine", "text/plain")
                return
            route = self.path.split("?", 1)[0]
            if route in ("/", "/report"):
                self._file(builder.out, "text/html; charset=utf-8", inject=True)
            elif route == "/mobile":
                self._file(builder.mobile, "text/html; charset=utf-8")
            elif route == "/packing.csv":
                self._file(builder.packing, "text/csv; charset=utf-8",
                           name=builder.packing.name)
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):  # noqa: N802
            if not self._from_here():
                self._send(403, b'{"ok":false,"error":"not from this machine"}',
                           "application/json")
                return
            if self.path != "/apply":
                self._send(404, b"not found", "text/plain")
                return
            # A bad length or body must get a reply: an exception here drops
            # the connection and the page sees nothing at all.
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0 or length > MAX_BODY:
                self._send(400, b'{"ok":false,"error":"empty or oversized"}',
                           "application/json")
                return
            try:
                text = self.rfile.read(length).decode("utf-8")
            except UnicodeDecodeError:
                self._send(400, b'{"ok":false,"error":"the checkpoint is not '
                                b'UTF-8 text"}', "application/json")
                return
            try:
                summary = builder.apply(text)
            except ValueError as err:
                body = {"ok": False, "error": str(err)}
                self._send(400, json.dumps(body).encode(), "application/json")
                return
            body = {"ok": True, "summary": summary,
                    "mobile": str(builder.mobile),
                    "packing": str(builder.packing)}
            self._send(200, json.dumps(body).encode(), "application/json")

        def log_message(self, fmt, *args):  # quiet: one line per apply only
            if self.command == "POST":
                super().log_message(fmt, *args)

    return Handler


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="legwork serve",
        description="Serve the report on localhost with an Apply button that "
                    "rebuilds the report, the mobile cue cards and the packing "
                    "list from the page's dials. Any other argument is passed "
                    "to the build.",
    )
    p.add_argument("--port", type=int, default=8931)
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoint.csv"),
                   help="Where Apply writes the dials, and what the first "
                        "build starts from if it exists. Default "
                        "checkpoint.csv.")
    p.add_argument("--no-browser", action="store_true",
                   help="Do not open the report in a browser.")
    args, build_args = p.parse_known_args(argv)

    builder = Builder(build_args, args.checkpoint)
    if args.checkpoint.exists():
        print(f"Starting from {args.checkpoint}")
    try:
        builder.build()
    except ValueError as err:
        raise SystemExit(str(err))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port),
                                             handler(builder))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Report      {url}")
    print(f"Cue cards   {url}mobile")
    print("Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
