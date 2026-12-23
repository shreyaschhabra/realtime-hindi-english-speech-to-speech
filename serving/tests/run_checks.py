#!/usr/bin/env python3
"""Protocol checks of service/server.py with the fake engine (no model, CPU). Run: python3 tests/service/run_checks.py"""
import asyncio, json, os, sys, tempfile, wave
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import aiohttp
import numpy as np
from aiohttp.test_utils import TestServer
import server, client_check
from engines import FakeEngine, FRAME

ok = []
def check(name, good, info=""): ok.append(good); print("PASS" if good else "FAIL", name, "" if good else info)


def wav(seconds):
    p = tempfile.mktemp(suffix=".wav")
    with wave.open(p, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(b"\x01\x00" * int(24000 * seconds))
    return p


async def with_server(engine, fn, deadline=27.0, marker_delay=0.0, tail_max=1.0):
    app = server.make_app(lambda: engine, deadline, marker_delay, tail_max)
    srv = TestServer(app); await srv.start_server()
    for _ in range(200):
        if app["service"].ready:
            break
        await asyncio.sleep(0.02)
    try:
        return await fn(srv, app["service"])
    finally:
        await srv.close()


async def main():
    async def normal(srv, svc):
        async with aiohttp.ClientSession() as s, s.get(srv.make_url("/health")) as r:
            check("health 200 when ready", r.status == 200)
        res = await client_check.main(str(srv.make_url("/ws")), wav(1.0))
        rec, log = svc.sessions[-1], svc.engine.log
        n = rec["frames_in"]
        check("no protocol problems", res["problems"] == [], res)
        check("input end marker fed exactly once", log.count("marker") == 1, log)
        check("marker comes right after the last real frame (13 frames for 1.0 s)", log.index("marker") == 13 == rec["input_end_at"], log)
        check("completed, not forced", rec["completed"] and not rec["forced"], rec)
        # delay 2, tail 5: outputs from step 3 up to and including the end token's frame; the next frame is quiet
        check("all audio sent including the end frame and the 2 drain frames after it",
              rec["frames_out"] == len(log) - 2 - 1 and rec["tail_frames"] == 2, (rec, len(log)))
        res2 = await client_check.main(str(srv.make_url("/ws")), wav(0.5))
        check("second session starts fresh", res2["problems"] == [] and svc.engine.log.index("marker") == 7, svc.engine.log)

    async def never(srv, svc):
        res = await client_check.main(str(srv.make_url("/ws")), wav(0.4))
        rec = svc.sessions[-1]
        check("never-ending model is completed at the deadline and recorded as forced",
              rec["forced"] and rec["completed"] and res["problems"] == [] and 0.9 <= res["complete_after_input_end_s"] <= 2.0, (rec, res))

    async def early(srv, svc):
        res = await client_check.main(str(srv.make_url("/ws")), wav(1.0))
        rec = svc.sessions[-1]
        check("early end: only the end frame and 2 drain frames, completes only after input_end",
              rec["early_end"] and rec["frames_out"] == 4 and rec["completed"] and not rec["forced"] and res["problems"] == [], (rec, res))

    async def odd_chunks(srv, svc):
        async with aiohttp.ClientSession() as s, s.ws_connect(srv.make_url("/ws")) as ws:
            await ws.send_str(json.dumps({"type": "session_start", "session_id": "x"}))
            data = b"\0" * 3840 * 5
            for i in range(0, len(data), 1000):
                await ws.send_bytes(data[i:i + 1000])
            await ws.send_str(json.dumps({"type": "input_end", "session_id": "x", "valid_samples": 9600}))
            for _ in range(10):
                if not ws.closed:
                    await ws.send_bytes(b"\0" * 3840)
                await asyncio.sleep(0.02)
            texts = [m.data async for m in ws if m.type == aiohttp.WSMsgType.TEXT]
        check("frames split across messages are reassembled; one session_complete",
              svc.sessions[-1]["input_end_at"] == 5 and len(texts) == 1 and json.loads(texts[0])["session_id"] == "x", (svc.sessions[-1], texts))

    async def abort(srv, svc):
        async with aiohttp.ClientSession() as s, s.ws_connect(srv.make_url("/ws")) as ws:
            await ws.send_str(json.dumps({"type": "session_start", "session_id": "a"})); await ws.send_bytes(b"\0" * 3840)
        res = await client_check.main(str(srv.make_url("/ws")), wav(0.3))
        check("a client that leaves early does not block the next session", res["problems"] == [], res)

    async def tail(srv, svc):
        res = await client_check.main(str(srv.make_url("/ws")), wav(1.0))
        rec = svc.sessions[-1]
        check("audible frames after the end token are sent", rec["tail_frames"] == 3 and res["problems"] == [], (rec, res))

    async def long_tail(srv, svc):
        res = await client_check.main(str(srv.make_url("/ws")), wav(1.0))
        rec = svc.sessions[-1]
        check("audible tail stops at the cap", rec["tail_frames"] == 5 and not rec["forced"] and res["problems"] == [], (rec, res))

    async def logged(srv, svc):
        res = await client_check.main(str(srv.make_url("/ws")), wav(1.0))
        rec = svc.sessions[-1]
        check("blocked end tokens are placed against the input, and the frame after the end is measured",
              rec["blocked_at"] == [[5, None]] and rec["end_at_frame"] > rec["input_end_at"]
              and rec["after_end_rms"] == 0.0 and rec["blocked_end"] == 1 and res["problems"] == [], rec)

    class Guarded(FakeEngine):
        """FakeEngine with a stand-in guard that acts on the fifth input step."""
        def start(self):
            super().start()
            self.guard = type("G", (), {"counts": {"blocked_end": 0, "unsure_wait": 0}})()

        def step(self, pcm):
            out = super().step(pcm)
            if self.n == 5:
                self.guard.counts["blocked_end"] += 1
            return out

    async def late_marker(srv, svc):
        res = await client_check.main(str(srv.make_url("/ws")), wav(1.0))
        rec, log = svc.sessions[-1], svc.engine.log
        check("delayed marker is fed once, 5 frames after input_end",
              log.count("marker") == 1 and rec["marker_after"] == 5 and log.index("marker") == 18
              and rec["completed"] and not rec["forced"] and res["problems"] == [], (rec, log))

    class QuietThenLoud(FakeEngine):
        """Frame right after the end token is quiet, the one after it is audible (the 2-frame audio lag)."""
        def step(self, pcm):
            r = super().step(pcm)
            if r is None or self.ended_at is None or self.n == self.ended_at:
                return r
            after = self.n - self.ended_at
            return np.full(FRAME, 0.2 if after == 2 else 0.0, np.float32), r[1]

    async def drain(srv, svc):
        res = await client_check.main(str(srv.make_url("/ws")), wav(1.0))
        rec = svc.sessions[-1]
        check("quiet frame right after the end token does not cut the audible frame behind it",
              rec["tail_frames"] == 2 and res["problems"] == [], (rec, res))

    defaults = server.engine_options({})
    check("default decode is greedy, PAD penalty 2, unsure-wait off, no adapter",
          defaults["pad_penalty"] == 2.0 and defaults["sampling"] == {"use_sampling": False} and defaults["min_conf"] == 0.0
          and defaults["lora_path"] is None, defaults)
    check("adapter path comes from LORA_PATH", server.engine_options({"LORA_PATH": "/m/a.pt"})["lora_path"] == "/m/a.pt")
    await with_server(QuietThenLoud(), drain)
    await with_server(FakeEngine(), normal)
    await with_server(FakeEngine(audible_tail=3), tail)
    await with_server(FakeEngine(audible_tail=100), long_tail, tail_max=0.4)
    await with_server(FakeEngine(), late_marker, marker_delay=0.4)
    await with_server(Guarded(), logged)
    await with_server(FakeEngine(tail=None), never, deadline=1.0)
    await with_server(FakeEngine(early_end_at=4), early)
    await with_server(FakeEngine(), odd_chunks)
    await with_server(FakeEngine(), abort)
    slow = server.make_app(lambda: (__import__("time").sleep(1.0), FakeEngine())[1]); srv = TestServer(slow); await srv.start_server()
    async with aiohttp.ClientSession() as s, s.get(srv.make_url("/health")) as r:
        check("health 503 while loading", r.status == 503, r.status)
    await asyncio.sleep(1.5); await srv.close()
    print(f"{sum(ok)} of {len(ok)} checks pass"); sys.exit(0 if all(ok) else 1)


asyncio.run(main())
