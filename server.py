"""
AI Discussion Tool — Lokaler Server
Startet einen Webserver auf http://localhost:8080
Leitet Gemini-API-Calls weiter (CORS-Proxy).

Verwendung:
  pip install requests
  python server.py

Dann im Browser: http://localhost:8080
"""

import json
import os
import sys
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse

try:
    import requests
except ImportError:
    print("Das Paket 'requests' wird benötigt.")
    print("Installation: pip install requests")
    sys.exit(1)

PORT = 8080
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


class ProxyHandler(SimpleHTTPRequestHandler):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=SCRIPT_DIR, **kwargs)

    def do_POST(self):
        # Proxy for Gemini API
        if self.path.startswith("/gemini-proxy/"):
            self._proxy_gemini()
        # Proxy for Claude API
        elif self.path.startswith("/claude-proxy/"):
            self._proxy_claude()
        else:
            self.send_error(404)

    def _proxy_gemini(self):
        # Path: /gemini-proxy/<model>:generateContent?key=<key>
        target_path = self.path.replace("/gemini-proxy/", "", 1)
        target_url = f"https://generativelanguage.googleapis.com/v1beta/models/{target_path}"

        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length) if content_length else b""

        try:
            resp = requests.post(
                target_url,
                headers={"Content-Type": "application/json"},
                data=body,
                timeout=120,
            )
            self._send_proxy_response(resp.status_code, resp.text)
        except Exception as e:
            self._send_proxy_response(500, json.dumps({"error": str(e)}))

    def _proxy_claude(self):
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length) if content_length else b""

        api_key = self.headers.get("x-api-key", "")

        try:
            resp = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                },
                data=body,
                timeout=120,
            )
            self._send_proxy_response(resp.status_code, resp.text)
        except Exception as e:
            self._send_proxy_response(500, json.dumps({"error": str(e)}))

    def _send_proxy_response(self, status, body_text):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body_text.encode("utf-8"))

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, x-api-key")
        self.end_headers()

    def log_message(self, format, *args):
        msg = format % args
        if "GET /favicon" not in msg:
            print(f"  {msg}")


if __name__ == "__main__":
    print(f"AI Discussion Tool")
    print(f"Server startet auf http://localhost:{PORT}")
    print(f"Dateien aus: {SCRIPT_DIR}")
    print(f"Stoppen mit Ctrl+C\n")

    server = HTTPServer(("", PORT), ProxyHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer beendet.")
        server.server_close()
