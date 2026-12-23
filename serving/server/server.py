"""Streaming speech-to-speech service (problem statement section 5.1).

WebSocket /ws, one connection per session; GET /health returns 200 once the model is loaded.
Client: session_start (JSON), 80 ms PCM16 frames, input_end (JSON, valid_samples), then silent frames.
Server: PCM16 binary frames (80 ms each), then exactly one session_complete text frame, nothing after it.

Rules built in:
  * input end marker is fed once, MARKER_DELAY_S (default 0) after input_end;
  * the model cannot end before it has received the marker (guards.py);
  * produced audio is never cut: the frame carrying the output end token is sent, and so are the following frames
    while they are still audible, at most TAIL_MAX_S (default 1). The first MIN_DRAIN frames (default 2) after the end
    token are sent even if quiet, because the audio lags its text end token by about 2 frames (160 ms);
  * if the model has not ended by DEADLINE seconds after input_end, the session is completed and logged forced=true;
  * receiving never waits for the model (frames are queued);
  * if the end token still comes before input_end (guard off), nothing more is sent after the audible tail and the
    session is completed at input_end (logged early_end).
"""
import asyncio
import json
import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from aiohttp import WSMsgType, web

from engines import FRAME, SAMPLE_RATE, FakeEngine, HibikiEngine

log = logging.getLogger("s2s")
FRAME_BYTES = FRAME * 2
DEADLINE = float(os.environ.get("DEADLINE_S", "27"))  # the limit is 30 s after input_end


MARKER_DELAY = float(os.environ.get("MARKER_DELAY_S", "0"))
TAIL_MAX = float(os.environ.get("TAIL_MAX_S", "1"))
QUIET_RMS = float(os.environ.get("QUIET_RMS", "0.01"))
MIN_DRAIN = int(os.environ.get("MIN_DRAIN", "2"))  # frames after the end token that are sent even if quiet
# Decode defaults = the settings every team number was measured with (greedy, PAD penalty 2, no unsure-wait).
# Penalty 0 left 174 of 401 dev-real clips of SFT_FULL+GRPO-120 never ending (3 Dec sweep).
PAD_PENALTY_DEFAULT = "2"
SAMPLING_DEFAULT = '{"use_sampling": false}'
MIN_CONF_DEFAULT = "0"  # unsure-wait is off: it has never been run on the real model


def to_pcm16(x):
    return (np.clip(x, -1.0, 1.0) * 32767).astype("<i2").tobytes()


class Service:
    def __init__(self, deadline=DEADLINE, marker_delay=MARKER_DELAY, tail_max=TAIL_MAX):
        self.engine, self.ready, self.deadline = None, False, deadline
        self.marker_frames = round(marker_delay * SAMPLE_RATE / FRAME)
        self.tail_frames = round(tail_max * SAMPLE_RATE / FRAME)
        self.lock = asyncio.Lock()
        self.gpu = ThreadPoolExecutor(max_workers=1)  # every model call runs on this one thread
        self.sessions = []  # per-session record, also written to the log

    async def run(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self.gpu, fn, *args)

    async def load(self, factory):
        engine = await self.run(factory)
        await self.run(engine.start)
        for _ in range(8):  # compile kernels before the first real session
            await self.run(engine.step, np.zeros(FRAME, np.float32))
        await self.run(engine.step, None)
        self.engine, self.ready = engine, True
        log.info("model ready")

    async def health(self, _):
        return web.Response(status=200 if self.ready else 503, text="ok" if self.ready else "loading")

    async def handle(self, request):
        ws = web.WebSocketResponse(max_msg_size=1 << 22)
        await ws.prepare(request)
        queue = asyncio.Queue()

        async def reader():
            buf = b""
            try:
                async for m in ws:
                    if m.type == WSMsgType.BINARY:
                        buf += m.data
                        while len(buf) >= FRAME_BYTES:
                            queue.put_nowait(("audio", buf[:FRAME_BYTES]))
                            buf = buf[FRAME_BYTES:]
                    elif m.type == WSMsgType.TEXT:
                        d = json.loads(m.data)
                        queue.put_nowait((d.get("type"), d))
            finally:
                queue.put_nowait(("closed", None))

        read_task = asyncio.create_task(reader())
        try:
            while not self.ready:
                await asyncio.sleep(0.05)
            async with self.lock:
                await self.session(ws, queue)
        finally:
            read_task.cancel()
            if not ws.closed:
                await ws.close()
        return ws

    async def session(self, ws, queue):
        kind, start = await queue.get()
        while kind != "session_start":
            if kind == "closed":
                return
            kind, start = await queue.get()
        rec = {"session_id": start.get("session_id"), "frames_in": 0, "frames_out": 0, "forced": False,
               "early_end": False, "completed": False, "input_end_at": None, "marker_after": None,
               "tail_frames": 0, "end_at_frame": None, "after_end_rms": None, "blocked_at": []}
        self.sessions.append(rec)
        await self.run(self.engine.start)
        deadline = None
        ending, marker_wait = False, None  # marker_wait: silent frames still to pass before the marker

        async def send(pcm):
            await ws.send_bytes(to_pcm16(pcm))
            rec["frames_out"] += 1

        async def emit(result):
            """Send this step's audio; True once the output is complete."""
            nonlocal ending
            if result is None:
                return False
            pcm, ended = result
            if not ending:
                await send(pcm)  # includes the frame that carries the end token
                ending = ended
                if ending:
                    rec["end_at_frame"] = rec["frames_in"]
                return ending and max(self.tail_frames, MIN_DRAIN) == 0
            level = float(np.sqrt(np.mean(np.square(pcm))))
            if rec["after_end_rms"] is None:  # first frame after the end token, sent or not
                rec["after_end_rms"] = round(level, 5)
            if rec["tail_frames"] >= MIN_DRAIN and level < QUIET_RMS:
                return True
            await send(pcm)
            rec["tail_frames"] += 1
            return rec["tail_frames"] >= max(self.tail_frames, MIN_DRAIN)

        async def step(x):
            """One model step; records where the end guard acted, as (input frame, frames since input_end)."""
            guard = getattr(self.engine, "guard", None)
            seen = guard.counts["blocked_end"] if guard is not None else 0
            result = await self.run(self.engine.step, x)
            if guard is not None and guard.counts["blocked_end"] > seen:
                since = None if rec["input_end_at"] is None else rec["frames_in"] - rec["input_end_at"]
                rec["blocked_at"].append([rec["frames_in"], since])
            return result

        async def feed_marker():
            nonlocal marker_wait
            marker_wait = None
            rec["marker_after"] = rec["frames_in"] - rec["input_end_at"]
            return await emit(await step(None))

        done = False
        while not (done and deadline is not None):
            timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
            if timeout == 0.0:
                rec["forced"] = True
                break
            try:
                kind, data = await asyncio.wait_for(queue.get(), timeout)
            except asyncio.TimeoutError:
                rec["forced"] = True
                break
            if kind == "closed":
                log.warning("closed early: %s", rec)
                return
            if kind == "audio":
                rec["frames_in"] += 1
                if done:  # ended before the speaker did: send nothing more, complete at input_end
                    continue
                x = np.frombuffer(data, "<i2").astype(np.float32) / 32768.0
                done = await emit(await step(x))
                rec["early_end"] = rec["early_end"] or (ending and deadline is None)
                if marker_wait is not None and not done:
                    marker_wait -= 1
                    if marker_wait == 0:
                        done = await feed_marker()
            elif kind == "input_end" and deadline is None:
                deadline = time.monotonic() + self.deadline
                rec["input_end_at"] = rec["frames_in"]
                valid = data.get("valid_samples")
                if valid is not None and math.ceil(valid / FRAME) != rec["frames_in"]:
                    log.warning("valid_samples %s implies %s frames, received %s", valid, math.ceil(valid / FRAME), rec["frames_in"])
                if not done:
                    if self.marker_frames:
                        marker_wait = self.marker_frames
                    else:
                        done = await feed_marker()
        guard = getattr(self.engine, "guard", None)
        if guard is not None:
            rec.update(guard.counts)
        if not ws.closed:
            await ws.send_str(json.dumps({"type": "session_complete", "session_id": rec["session_id"]}))
            rec["completed"] = True
        log.info("session %s", json.dumps(rec))


def make_app(factory, deadline=DEADLINE, marker_delay=MARKER_DELAY, tail_max=TAIL_MAX):
    service = Service(deadline, marker_delay, tail_max)
    app = web.Application()
    app["service"] = service
    app.router.add_get("/ws", service.handle)
    app.router.add_get("/health", service.health)

    async def on_start(app):
        app["loader"] = asyncio.create_task(service.load(factory))

    app.on_startup.append(on_start)
    return app


def engine_options(env):
    """Decode settings from the environment, with the defaults above."""
    return dict(pad_penalty=float(env.get("PAD_PENALTY", PAD_PENALTY_DEFAULT)),
                sampling=json.loads(env.get("SAMPLING_JSON", SAMPLING_DEFAULT)), seed=int(env.get("SEED", "42")),
                min_conf=float(env.get("MIN_CONF", MIN_CONF_DEFAULT)), max_hold=int(env.get("MAX_HOLD", "12")),
                block_early_end=env.get("BLOCK_EARLY_END", "1") == "1", lora_path=env.get("LORA_PATH") or None,
                lora_scale=float(env.get("LORA_SCALE", "1")))


def factory_from_env():
    if os.environ.get("ENGINE") == "fake":
        return lambda: FakeEngine()
    d = os.environ.get("MODEL_DIR", "/models")
    return lambda: HibikiEngine(
        os.environ.get("MODEL_FILE", f"{d}/model.safetensors"), f"{d}/mimi.safetensors", f"{d}/tokenizer.model",
        f"{d}/config.json", **engine_options(os.environ))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    web.run_app(make_app(factory_from_env()), host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
