"""Stand-in judge for the GRPO dry run: OpenAI-style /v1/chat/completions, verdict varies with the prompt so groups have spread."""
import hashlib, http.server, json, sys, re
class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        text = body['messages'][0]['content']
        h = int(hashlib.sha256(text.encode()).hexdigest(), 16)
        n = len(re.findall(r'\[piece \d+\]|\n\d+[.)]', text)) or 1
        miss = [1 + (h >> 8) % 3] if h % 3 == 0 else []
        bad = [{"p": 1 + (h >> 12) % n, "type": "number", "sev": "major", "premature": False}] if h % 5 == 0 else []
        v = {"points": ["p1", "p2", "p3"], "missing": miss, "wrong": [[1, "major", "number"]] if bad else [],
             "score": 40 + h % 56, "bad": bad}
        out = json.dumps({"choices": [{"message": {"content": json.dumps(v)}}]}).encode()
        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers(); self.wfile.write(out)
    def log_message(self, *a): pass
http.server.ThreadingHTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()
