import os, threading
MODE = os.environ.get("FAKE_MODE", "done")   # done | hang | wrongbit
class _S: connected = True
class FpgaConsole:
    def __init__(self, url):
        self.sio = _S(); self._cond = threading.Condition(); self.gdb_text = ""
        nm = os.environ["FPGA_BITSTREAM"] if MODE != "wrongbit" else "other.bit"
        self._state = {"flash_state": {"nv_bitstream_name": nm}}
        self.uart_text = "REPLAY OF THE PREVIOUS BOOT: TRAPTEST: done\n"; self.calls = []
    def connect(self): self.calls.append("connect")
    def lock(self): print("fake lock")
    def unlock(self): print("fake unlock")
    def power(self, on): print("fake power", on)
    def upload_boot_image(self, n, p):
        print("fake upload", n, os.path.getsize(p)); self.sizes = getattr(self, "sizes", {}); self.sizes[n] = os.path.getsize(p)
        if os.environ.get("FAKE_UPLOAD_FAIL") and n.startswith(os.environ["FAKE_UPLOAD_FAIL"]): raise RuntimeError("fake upload failure")
    def gdb_start(self): pass
    def gdb_stop(self): pass
    def close(self): pass
    def gdb_cmd(self, c, p, timeout=0):
        print("fake gdb", c, "timeout=%.0f" % timeout); w = ""
        if c.startswith("monitor load_image images/"):
            n, a = c.split()[2][len("images/"):], c.split()[3]; sz = getattr(self, "sizes", {}).get(n)
            m = os.environ.get("FAKE_WRITTEN", "exact") if n.startswith("ir-") else "exact"
            if sz is None or m == "none": w = "Error: couldn't open images/%s" % n
            elif m == "exact": w = "%d bytes written at address %s" % (sz, a)
            elif m == "short": w = "%d bytes written at address %s" % (sz - 1, a)
            elif m == "wrongaddr": w = "%d bytes written at address 0x80000000" % sz
            w += "\ndownloaded %s bytes in 1.0s\n" % sz
        self.gdb_text += c + "\n" + w + p; return c + "\n" + w + p
    def _emit(self, ev, text=""):
        print("fake emit", ev, repr(text))
        if text == "continue\n":
            L = open(os.environ["FAKE_LOG"], errors="replace").read().split("\n")[:int(os.environ.get("FAKE_LINES", "600"))]
            if MODE == "hang": L = L[:200]
            self.uart_text += "\n".join(L)

# aperture fakes (2026-11-25): switches, an LED word derived from the switch value, and a log of every value held
def _fk_switch_is(self, b): return bool(getattr(self, "sw", 0) >> b & 1)
def _fk_set_switch(self, b, on):
    self.sw = (getattr(self, "sw", 0) & ~(1 << b)) | (int(on) << b)
    open(os.environ["FAKE_SWLOG"], "a").write(f"{self.sw}\n")
def _fk_latest(self, ev):
    v = getattr(self, "sw", 0) ^ 0x5a
    return {"states": [bool(v >> i & 1) for i in range(8)]}
FpgaConsole._switch_is = _fk_switch_is; FpgaConsole.set_switch = _fk_set_switch; FpgaConsole.latest = _fk_latest
