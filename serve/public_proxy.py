#!/usr/bin/env python3
"""Public front for the lens server: forwards only what the loom uses, streams responses through.

  GET   /health /props /v1/models
  POST  /completion /tokenize /detokenize /jlens /steer
  (and OPTIONS on those, for the browser's cross-origin check; llama-server answers it)

Everything else is 404: /slots would show other people's prompts, /metrics and the rest are not needed. /steer requests
(steering and guided sampling) get their exposure-log group prefixed with "public-" and a note, so public use is
counted separately in the welfare log. One line per request goes to stdout (method, path, status, bytes, seconds; no
bodies).

usage: public_proxy.py [--port 8156] [--upstream 127.0.0.1:8056] [--host 127.0.0.1]
"""
import argparse
import http.client
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument('--port', type=int, default=8156)
ap.add_argument('--host', default='127.0.0.1')
ap.add_argument('--upstream', default='127.0.0.1:8056')
a = ap.parse_args()
UP_HOST, UP_PORT = a.upstream.rsplit(':', 1)
GET = {'/health', '/props', '/v1/models'}
POST = {'/completion', '/tokenize', '/detokenize', '/jlens', '/steer'}
MAX_BODY = 4 << 20
HOP = {'connection', 'keep-alive', 'transfer-encoding', 'te', 'trailer', 'upgrade', 'proxy-connection', 'content-length'}


class Proxy(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        pass

    def _deny(self, code, msg):
        body = json.dumps({'error': {'code': code, 'message': msg}}).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _forward(self, method):
        t0, path, n_out, status = time.time(), self.path.split('?', 1)[0], 0, 0
        try:
            allowed = GET if method == 'GET' else POST if method == 'POST' else GET | POST
            if path not in allowed:
                status = 404
                return self._deny(404, 'not available here')
            body = None
            if method == 'POST':
                n = int(self.headers.get('Content-Length') or 0)
                if n > MAX_BODY:
                    status = 413
                    return self._deny(413, 'request too large')
                body = self.rfile.read(n)
                if path == '/steer':
                    try:
                        j = json.loads(body)
                        j['log_group'] = 'public-' + (j.get('log_group') or 'steer')
                        j['note'] = 'public loom' + ('; ' + j['note'] if j.get('note') else '')
                        body = json.dumps(j).encode()
                    except (ValueError, AttributeError):
                        status = 400
                        return self._deny(400, 'bad json')
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP and k.lower() != 'host'}
            if body is not None:
                headers['Content-Length'] = str(len(body))
            up = http.client.HTTPConnection(UP_HOST, int(UP_PORT), timeout=900)
            try:
                up.request(method, path, body=body, headers=headers)
                r = up.getresponse()
                status = r.status
                self.send_response(r.status, r.reason)
                for k, v in r.getheaders():
                    if k.lower() not in HOP:
                        self.send_header(k, v)
                length = r.getheader('Content-Length')
                if length is not None:
                    self.send_header('Content-Length', length)
                else:
                    self.send_header('Transfer-Encoding', 'chunked')
                self.end_headers()
                while True:
                    chunk = r.read1(65536)
                    if not chunk:
                        break
                    n_out += len(chunk)
                    if length is not None:
                        self.wfile.write(chunk)
                    else:
                        self.wfile.write(b'%x\r\n%s\r\n' % (len(chunk), chunk))
                    self.wfile.flush()
                if length is None:
                    self.wfile.write(b'0\r\n\r\n')
            finally:
                up.close()  # also when the client went away: llama-server then stops the request
        except (BrokenPipeError, ConnectionResetError):
            status = status or 499
            self.close_connection = True
        except (OSError, http.client.HTTPException) as e:
            status = 502
            try:
                self._deny(502, 'lens server unavailable: ' + type(e).__name__)
            except OSError:
                pass
        finally:
            print(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {method} {path} {status} {n_out} {time.time() - t0:.1f}s', flush=True)

    def do_GET(self):
        self._forward('GET')

    def do_POST(self):
        self._forward('POST')

    def do_OPTIONS(self):
        self._forward('OPTIONS')


ThreadingHTTPServer.daemon_threads = True
srv = ThreadingHTTPServer((a.host, a.port), Proxy)
print(f'public proxy on {a.host}:{a.port} -> {a.upstream}', file=sys.stderr, flush=True)
srv.serve_forever()
