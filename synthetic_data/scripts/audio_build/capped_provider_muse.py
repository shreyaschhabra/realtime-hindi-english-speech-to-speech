"""Muse (OpenRouter) provider with a hard USD cap on the real per-call cost reported by OpenRouter. Over the cap calls return blank without a network call."""
import os, sys, atexit, threading
from pathlib import Path
sys.path.insert(0, str(Path.home() / "Synthetic-Data-Generation-clone" / "scripts"))
import llm_provider as lp
CAP = float(os.environ["SPEND_CAP_USD"]); LEDGER = Path(os.environ["SPEND_LEDGER"])
BASE = float(LEDGER.read_text() or 0) if LEDGER.exists() else 0.0
def build(config):
    p = lp.build(config)
    inner = p.llm
    client = getattr(inner, "_inner", inner)
    orig = client.complete; lock = threading.Lock()
    def save(): LEDGER.write_text(f"{BASE + client.spent:.6f}")
    def guarded(request):
        with lock:
            if BASE + client.spent >= CAP:
                save(); raise lp.MuseEmpty("spend cap reached")
        r = orig(request); save(); return r
    client.complete = guarded
    atexit.register(save)
    return p
