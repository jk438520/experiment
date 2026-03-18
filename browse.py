import http.server
import socketserver
import webbrowser
import threading
import sys

PORT = 8000
DIRECTORY = "."

class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    # Disable logging for cleaner terminal output
    def log_message(self, format, *args):
        pass

def start_server():
    try:
        with socketserver.TCPServer(("", PORT), Handler) as httpd:
            print(f"Server started at http://localhost:{PORT}")
            print("To stop the server, press Ctrl+C")
            httpd.serve_forever()
    except OSError:
        # Port might be in use, try finding an available one
        print(f"Port {PORT} is in use. Trying port {PORT+1}...")
        try:
            with socketserver.TCPServer(("", PORT+1), Handler) as httpd:
                print(f"Server started at http://localhost:{PORT+1}")
                print("To stop the server, press Ctrl+C")
                httpd.serve_forever()
        except OSError as e:
            print(f"Error starting server: {e}")
            sys.exit(1)

if __name__ == "__main__":
    print("Starting Dataset Browser Server...")
    print(f"Please open http://localhost:{PORT}/browse.html in your browser.")
    start_server()
