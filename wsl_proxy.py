#!/usr/bin/env python3
"""Zero-firewall WSL2 -> Windows 127.0.0.1:8085 HTTP/SSE bridge via WSL interop."""
import http.server
import socketserver
import subprocess
import sys

WIN_CURL = "/mnt/c/Windows/System32/curl.exe"
TARGET_BASE = "http://127.0.0.1:8086"
LISTEN_PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8085


class ProxyHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _forward(self, method):
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            chunks = []
            while True:
                line = self.rfile.readline().strip()
                if not line:
                    break
                sz = int(line.split(b";")[0], 16)
                if sz == 0:
                    self.rfile.readline()
                    break
                chunks.append(self.rfile.read(sz))
                self.rfile.readline()
            body = b"".join(chunks)
        else:
            cl = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(cl) if cl > 0 else b""
        is_stream = b'"stream":true' in body.replace(b" ", b"")

        cmd = [WIN_CURL, "-sS", "-N", "-H", "Expect:", "-X", method, f"{TARGET_BASE}{self.path}"]
        ct = self.headers.get("Content-Type")
        if ct:
            cmd += ["-H", f"Content-Type: {ct}"]
        if body:
            cmd += ["--data-binary", "@-"]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        if body:
            proc.stdin.write(body)
        proc.stdin.close()

        if is_stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                while True:
                    chunk = proc.stdout.read(256)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except BrokenPipeError:
                proc.kill()
            proc.wait()
        else:
            out = proc.stdout.read()
            proc.wait()
            self.send_response(200 if proc.returncode == 0 else 502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(out)

    def do_GET(self):
        self._forward("GET")

    def do_POST(self):
        self._forward("POST")

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Content-Length", "0")
        self.end_headers()


class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    with ThreadedTCPServer(("127.0.0.1", LISTEN_PORT), ProxyHandler) as srv:
        print(f"[PROXY] WSL2 http://127.0.0.1:{LISTEN_PORT} -> Windows {TARGET_BASE}", flush=True)
        srv.serve_forever()
