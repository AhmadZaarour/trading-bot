"""Minimal WSGI status and health endpoints."""


def app(environ, start_response):
    path = environ.get("PATH_INFO", "/")

    if path in ("/", ""):
        body = b"trading-bot is running.\n"
        start_response("200 OK", [("Content-Type", "text/plain; charset=utf-8")])
        return [body]

    if path == "/health":
        start_response("200 OK", [("Content-Type", "text/plain; charset=utf-8")])
        return [b"ok"]

    start_response("404 Not Found", [("Content-Type", "text/plain; charset=utf-8")])
    return [b"not found"]
