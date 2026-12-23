#!/usr/bin/env python3
"""Plays one WAV (24 kHz mono PCM16) to the server like the harness: real-time 80 ms frames, input_end, silence.

Usage: python3 client_check.py ws://localhost:8000/ws in.wav [out.wav]   Prints timing and protocol violations."""
import asyncio, json, sys, time, wave
import aiohttp

FRAME_BYTES = 3840


async def main(url, path, out=None, realtime=True):
    with wave.open(path, "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (24000, 1, 2), "need 24 kHz mono 16-bit"
        pcm = w.readframes(w.getnframes())
    frames = [pcm[i:i + FRAME_BYTES].ljust(FRAME_BYTES, b"\0") for i in range(0, len(pcm), FRAME_BYTES)]
    got, problems, completed, end_sent = [], [], None, [None]
    async with aiohttp.ClientSession() as s, s.ws_connect(url, max_msg_size=1 << 22) as ws:
        await ws.send_str(json.dumps({"type": "session_start", "session_id": "s-0001", "sample_rate": 24000,
                                      "encoding": "pcm_s16le", "source_language": "hi", "target_language": "en"}))
        t0 = time.monotonic()

        async def send():
            for k, f in enumerate(frames):
                if realtime:
                    await asyncio.sleep(max(0, t0 + k * 0.08 - time.monotonic()))
                await ws.send_bytes(f)
            await ws.send_str(json.dumps({"type": "input_end", "session_id": "s-0001", "valid_samples": len(pcm) // 2}))
            end_sent[0] = time.monotonic()
            while not ws.closed and completed is None:
                await asyncio.sleep(0.08)
                if completed is None and not ws.closed:
                    await ws.send_bytes(b"\0" * FRAME_BYTES)

        task = asyncio.create_task(send())
        async for m in ws:
            if m.type == aiohttp.WSMsgType.BINARY:
                if completed:
                    problems.append("audio after session_complete")
                if len(m.data) > 48000:
                    problems.append("audio frame over 1 s")
                got.append(m.data)
            elif m.type == aiohttp.WSMsgType.TEXT:
                d = json.loads(m.data)
                if d.get("type") != "session_complete" or completed:
                    problems.append(f"unexpected text {d}")
                completed = time.monotonic()
        task.cancel()
    if completed is None:
        problems.append("no session_complete")
    elif end_sent[0] and completed - end_sent[0] > 30:
        problems.append("complete later than 30 s after input_end")
    if out:
        with wave.open(out, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(b"".join(got))
    res = {"input_s": round(len(pcm) / 48000, 2), "output_s": round(sum(map(len, got)) / 48000, 2),
           "complete_after_input_end_s": round(completed - end_sent[0], 2) if completed and end_sent[0] else None,
           "problems": problems}
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:4]))
