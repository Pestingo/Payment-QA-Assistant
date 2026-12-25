"""Local-only web interface for Payment QA Assistant."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json
from assistant import make_assistant, load_records, stat, ROOT

class Handler(BaseHTTPRequestHandler):
    def log_message(self,format,*args):pass  # don't log user questions
    def respond(self,status,payload,content_type):
        self.send_response(status)
        self.send_header("Content-Type",content_type)
        self.send_header("Content-Length",str(len(payload)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.end_headers();self.wfile.write(payload)
    def json(self,status,obj):
        self.respond(status,json.dumps(obj).encode("utf-8"),"application/json; charset=utf-8")
    def do_GET(self):
        if self.path in ("/","/index.html"):
            self.respond(200,(ROOT/"web"/"index.html").read_bytes(),"text/html; charset=utf-8")
        elif self.path=="/api/metrics":self.json(200,{"metrics":stat(load_records()),"model":self.server.engine.encoder.name})
        else:self.json(404,{"error":"Not found"})
    def do_POST(self):
        if self.path!="/api/ask":return self.json(404,{"error":"Not found"})
        try:
            size=int(self.headers.get("Content-Length","0"))
            if not 0<size<=8192:raise ValueError("Invalid request size.")
            body=json.loads(self.rfile.read(size))
            if not isinstance(body,dict):raise ValueError("JSON object required.")
            self.json(200,self.server.engine.ask(body.get("question")))
        except (ValueError,UnicodeDecodeError) as e:self.json(400,{"error":str(e)})
    def do_OPTIONS(self):
        self.json(405,{"error":"Local same-origin requests only."})

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--port",type=int,default=8765);args=p.parse_args()
    http=HTTPServer(("127.0.0.1",args.port),Handler)
    http.engine=make_assistant()
    print(f"Payment QA Assistant: http://127.0.0.1:{args.port}",flush=True)
    try:http.serve_forever()
    except KeyboardInterrupt:pass
    finally:http.server_close()
if __name__=="__main__":main()
