"""Provider wrapper: hosted_writer (Haiku) plus a hard USD cap on estimated list-price spend across chunks.
Env: SPEND_CAP_USD, SPEND_LEDGER (file with spend before this process). Over the cap, calls raise EmptyReply (no network call, blank reply)."""
import os, sys, atexit, threading
from pathlib import Path
sys.path.insert(0, str(Path.home() / "Synthetic-Data-Generation-clone" / "scripts"))
import hosted_writer as hw

CAP = float(os.environ["SPEND_CAP_USD"]); LEDGER = Path(os.environ["SPEND_LEDGER"])
BASE = float(LEDGER.read_text() or 0) if LEDGER.exists() else 0.0
def build(config):
    p = hw.build(config)
    client = p.llm._inner
    orig = client._call
    lock = threading.Lock()
    def save():
        LEDGER.write_text(f"{BASE + client.spent:.6f}")
    def guarded(prefix, tail, max_tokens):
        with lock:
            if BASE + client.spent >= CAP:
                save(); raise hw.EmptyReply("spend cap reached")
        r = orig(prefix, tail, max_tokens); save(); return r
    client._call = guarded
    atexit.register(save)
    return p
