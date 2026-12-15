#!/usr/bin/env python3
"""Serve the slide deck on http://127.0.0.1:8764 (Python 3 standard library only).

    cd deliverables/slides && python3 serve.py            # then open the printed address
    python3 serve.py --open                                # also open the default browser
    python3 serve.py --port 9000

Why not `python3 -m http.server`: that server ignores Range requests, so the browser
cannot seek inside the .mp4 animations. This one answers `Range: bytes=a-b` with 206.
127.0.0.1 is a secure context, which WebGPU needs.
"""
import argparse
import os
import re
import sys
import webbrowser
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
RANGE = re.compile(r"bytes=(\d*)-(\d*)$")


class DeckHandler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".mjs": "text/javascript",
        ".json": "application/json",
        ".mp4": "video/mp4",
        ".wgsl": "text/plain",
    }

    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def send_head(self):
        self._remaining = None
        match = RANGE.match(self.headers.get("Range", "").strip())
        path = self.translate_path(self.path)
        if not match or not os.path.isfile(path):
            return super().send_head()
        size = os.path.getsize(path)
        first, last = match.groups()
        if first == "" and last == "":
            return super().send_head()
        if first == "":  # suffix form: the last N bytes
            start, end = max(size - int(last), 0), size - 1
        else:
            start, end = int(first), min(int(last), size - 1) if last else size - 1
        if start >= size or start > end:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        handle = open(path, "rb")
        handle.seek(start)
        self._remaining = end - start + 1
        self.send_response(HTTPStatus.PARTIAL_CONTENT)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(self._remaining))
        self.send_header("Last-Modified", self.date_time_string(os.path.getmtime(path)))
        self.end_headers()
        return handle

    def copyfile(self, source, outputfile):
        if self._remaining is None:
            return super().copyfile(source, outputfile)
        left = self._remaining
        while left > 0:
            chunk = source.read(min(64 * 1024, left))
            if not chunk:
                break
            outputfile.write(chunk)
            left -= len(chunk)

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser dropped a video request while seeking

    def log_message(self, fmt, *args):
        if self.server.verbose:
            super().log_message(fmt, *args)


def main():
    parser = argparse.ArgumentParser(description="Serve the CMPT 764 slide deck.")
    parser.add_argument("--port", type=int, default=8764)
    parser.add_argument("--open", action="store_true", help="open the deck in the default browser")
    parser.add_argument("--verbose", action="store_true", help="log every request")
    args = parser.parse_args()

    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(DeckHandler, directory=ROOT))
    except OSError as error:
        sys.exit(f"Port {args.port} is not free ({error}). Try: python3 serve.py --port {args.port + 1}")
    server.verbose = args.verbose
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Deck: {url}\nKeys: arrows / Space move, O overview, F fullscreen, P timer, B backup, 1-4 parts.\nStop: Ctrl+C")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
