#!/usr/bin/env python3
"""
Dedicated Frontend Server for VYRA Dashboard on port 5173.
Serves static assets from web/ directory with CORS and no-cache for development.
"""

import os
import sys
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DIST_DIR = os.path.join(REPO_ROOT, "web/dist")
WEB_DIR = DIST_DIR if os.path.isdir(DIST_DIR) else os.path.join(REPO_ROOT, "web")

class FrontendHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)

    def do_GET(self):
        # SPA routing fallback: if path is not a file, serve index.html
        path = self.translate_path(self.path)
        if not os.path.exists(path) and not os.path.splitext(self.path)[1]:
            self.path = "/index.html"
        return super().do_GET()

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

def run_frontend(port: int = 5173):
    server_address = ("0.0.0.0", port)
    httpd = ThreadingHTTPServer(server_address, FrontendHandler)
    print(f"\n[VYRA FRONTEND ONLINE] Interactive Dashboard accessible at http://localhost:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down frontend server...")
        httpd.server_close()

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5173
    run_frontend(port)
