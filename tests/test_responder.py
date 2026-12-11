"""Gemini reply fallback: a local fake Gemini server simulates success, quota exhaustion, slowness and a bad key.
The agent must always answer, fall back to templates, and skip a failing model during its cooldown."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agent import responder as R

MODE = {"value": "ok", "calls": 0}


class FakeGemini(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        MODE["calls"] += 1
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        m = MODE["value"]
        if m == "slow":
            time.sleep(2)
        if m == "quota":
            body = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                              "details": [{"retryDelay": "40s"}]}}
            code = 429
        elif m == "badkey":
            body, code = {"error": {"code": 400, "message": "API key not valid"}}, 400
        else:
            body = {"candidates": [{"content": {"parts": [{"text": "Hello from Gemini!"}]}}]}
            code = 200
        data = json.dumps(body).replace('"retryDelay": "40s"', '"retryDelay":"40s"').encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture()
def fake(monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), FakeGemini)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(R, "GEMINI_URL", f"http://127.0.0.1:{srv.server_port}/{{model}}")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "m-main")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "m-backup")
    monkeypatch.setenv("GEMINI_TIMEOUT", "1")
    R._COOLDOWN_UNTIL.clear()
    R._LAST_FAILURE.clear()
    MODE.update(value="ok", calls=0)
    yield
    srv.shutdown()


def write(r):
    return r.write("ASK_BUDGET", {"destination": "Goa"}, None, None, [{"role": "customer", "text": "goa"}])


def test_gemini_reply_used_when_available(fake):
    text, src = write(R.Responder())
    assert text == "Hello from Gemini!" and src == "gemini:m-main"


def test_quota_exhausted_falls_back_and_pauses(fake):
    MODE["value"] = "quota"
    r = R.Responder()
    text, src = write(r)
    assert src == "templates" and text and "quota exhausted" in r.last_error
    assert MODE["calls"] == 2                       # main model, then backup model
    MODE["calls"] = 0
    text, src = write(r)                            # both cooling down: no API call at all
    assert src == "templates" and MODE["calls"] == 0
    assert all("cooling down" in v for v in R.Responder.gemini_status().values())


def test_backup_model_used_when_main_is_out_of_quota(fake):
    R._COOLDOWN_UNTIL["m-main"] = time.time() + 60
    text, src = write(R.Responder())
    assert src == "gemini:m-backup"


def test_recovers_after_cooldown(fake):
    MODE["value"] = "quota"
    write(R.Responder())
    for m in list(R._COOLDOWN_UNTIL):
        R._COOLDOWN_UNTIL[m] = time.time() - 1      # cooldown over
    MODE["value"] = "ok"
    assert write(R.Responder())[1] == "gemini:m-main"


def test_slow_api_times_out_to_template(fake):
    MODE["value"] = "slow"
    t0 = time.time()
    text, src = write(R.Responder())
    assert src == "templates" and text and time.time() - t0 < 4


def test_bad_key_falls_back(fake):
    MODE["value"] = "badkey"
    r = R.Responder()
    assert write(r)[1] == "templates" and "HTTP 400" in r.last_error


def test_no_key_uses_templates(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    text, src = write(R.Responder())
    assert src == "templates" and text
