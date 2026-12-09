# Serves the built site on http://localhost:8000: python3 docs/serve.py [folder]
import http.server, os, sys

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "build", "1"))


class Handler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):                 # /api is the file api.html
        p = super().translate_path(path)
        return p + ".html" if not os.path.isfile(p) and os.path.isfile(p + ".html") else p


http.server.ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
