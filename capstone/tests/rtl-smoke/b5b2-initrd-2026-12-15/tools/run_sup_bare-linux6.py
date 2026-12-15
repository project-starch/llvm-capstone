#!/usr/bin/env python3
"""run_sup_bare-linux6.py : run_sup_bare-linux5.py (d581c5ae3c9756ae) plus an EXTERNAL INITRD for payloads over the
26,000,000 B cap (P1's route, train PREREG Addenda 229/231; board lane 2026-12-15). LX_INITRD=<path>:<sha256>:<addr>.
On the host, before the console is touched: the file's sha256 must equal <sha256>, and the firmware must hold exactly
one device tree whose bootargs carry exactly one initrdmem=<addr>,<size> equal to this file's address and byte size.
A firmware whose DTB names initrdmem while LX_INITRD is unset is refused too. Either refusal is a HARD STOP (rc 1).
On the board: the file is uploaded under ir-<sha12>.bin after the firmware, and JTAG-loaded at <addr> after the
firmware's load_image and before `continue`; OpenOCD's "<n> bytes written at address <a>" must name exactly the size
and the address, else HARD STOP (rc 1) with no continue. Without LX_INITRD the sequence is linux5's.
run_sup_bare-linux5.py : run_sup_bare-linux4.py with the aperture map of capstone-ariane 28fcbb646 (b5b2-wedgeap-flu, the
diagnostic seal): 192/195/229 now driven (wt_dcache wbuffer dbg_q; load_unit state_dbg_q), and 209/223 added (the three
wt_dcache_ctrl state copies, the wbuffer drain word), every one traced to its register at 28fcbb646. From 4: run_sup_bare-linux3.py plus the WEDGE SNAPSHOT on a silence stop (runtime's ruling, b5b2-spectest
Amendment 2): before the capture is written and before the power-off, on the SAME console session, every aperture of
run_sup_bare-snap.py's list is read (each twice; a bit-by-bit switch walk that never passes 191, dom_switch_log_clear at
904cd9c6b), parked at 0, and kept as LX_OUT/snapshot.txt. From 3: a SILENCE STOP: a run whose capture
grows by 0 bytes (from the continue on) for LX_SILENCE_S (default 1200) ends early, writes its capture and reports "end: SILENCE" (rc 3).
/init prints a tick every 120 s, so 20 min of no bytes is a wedge or a dead stream, never a quiet stage. From 2:
run_sup_bare-linux.py plus an incremental capture: every 30 s the run-scoped text so far is
written to LX_OUT/uart.partial.txt (tmp + rename), so a mid-run gate can be read. Otherwise unchanged:
the console capture for the first Linux boot on B5b-2 (runtime/b5b2-linux c3a45f1e9904,
capstone/tests/rtl-smoke/b5b2-linux-2026-11-25/PREREG.md). Named run_sup_bare-*.py so board-busy.py sees a board user.
Sequence (cold_boot's, run_ladder_perf_fpga.py:255-264, without the login): resident name check, upload under a
content-hashed name, power-cycle, `monitor reset halt` (R-73's covered case, dev 1e4c200c4c9b), `load_image` at
0x80000000, `set $pc = 0x80000000`, `set $a0 = 0`, `continue`. The capture is scoped to this run's own `continue`
(the console replays the previous boot on connect). Stop: "TRAPTEST: done" then a 20 s drain for the poweroff panic,
or LX_BOUND s (default 900) after the load. Env: FPGA_URL, FPGA_BITSTREAM, LX_IMG, LX_SHA, LX_OUT, LX_DRIVER_RS.
Exit 0 when "TRAPTEST: done" was seen, 2 at the bound, 1 on a stop before the load. Always powers off and unlocks."""
import itertools, os, sys, time, pathlib, hashlib, re, struct
sys.path.insert(0, os.environ["LX_DRIVER_RS"])
from fpga_driver import config as C                                   # noqa: E402
from fpga_driver.fpga_console import FpgaConsole                      # noqa: E402
from fpga_driver.run_rtl_smoke import POWER_ON_SETTLE, POWER_CYCLE_OFF  # noqa: E402

URL = os.environ.get("FPGA_URL") or sys.exit("FPGA_URL not set")
BITSTREAM = os.environ.get("FPGA_BITSTREAM") or sys.exit("FPGA_BITSTREAM not set")
IMG = pathlib.Path(os.environ["LX_IMG"]); SHA = os.environ["LX_SHA"]
OUT = pathlib.Path(os.environ["LX_OUT"]); OUT.mkdir(parents=True, exist_ok=True)
BOUND = float(os.environ.get("LX_BOUND", "900"))
INITRD = os.environ.get("LX_INITRD", "")
AVOID = frozenset({191})
# Driver status of every aperture at capstone-ariane 904cd9c6b (board lane, 2026-11-25, traced to the assign or the
# procedural write; the Anvil units from the generated .anvil.sv of 904cd9c6b's synthesis tree). D = driven, C = a
# constant in this build, U = undriven (an output nothing writes): C and U carry NO reading and are printed as such.
STATUS = {255: 'D', 224: 'D', 225: 'mixed: bit7 trace_buf_empty C1 (no tracer); bit3 dom_switch_busy C0; others D',
          226: 'mixed: bits 7,4,3,0 (data_valid, data_resp_ack, reg_valid, reg_resp_ack) C0; bits 6,5,2,1 D',
          227: 'mixed: bit6 dom_switch_commit_ack and bits 2-0 C0; bits 7,5,4,3 D',
          228: 'C 0x80 ({1, dom_switch_idx = 0})',
          192: 'D {wbuf return pending, cache-update req, its ack, write in flight, mem write req, its ack, ni_conflict (wt_dcache_wbuffer.sv:662 dbg_q[6:0]), commit[0].valid}',
          195: 'D {ldbuf_flushed[1:0], ldbuf_valid[1:0], load state[3:0]} (load_unit.sv:392 state_dbg_q)',
          209: 'D {ctrl port1 state[3:0], ctrl port0 state[3:0]} (wt_dcache_ctrl.sv:91 state_dbg_q; 0 IDLE 1 READ 2 MISS_REQ 3 MISS_WAIT 4 KILL_MISS 5 KILL_MISS_ACK 6 REPLAY_REQ 7 REPLAY_READ 8 WBUF_HOLD)',
          223: 'D {ctrl port2 state[3:0], wbuf full, gran_hazard, wbuf rd_req, rd_ack} (wt_dcache_ctrl / wt_dcache_wbuffer dbg_q[10:7])',
          229: 'D {load state[3:0], read-port reqs [2:0] (wt_dcache.sv:324 rd_req_dbg_q), 0}',
          204: 'D {0, 0, rvc_den_arm one-hot [3:0] (hit-dead, same-cycle inval, probe DEAD, timeout), ~valid, valid} (cva6.sv:1371; load_store_unit.sv:1822; CAPSTONE_ITFC_EN in the config pkg): 0x21 a latched timeout, 0x11 probe DEAD, 0x02 empty; first denial since reset, sticky',
          205: 'D rvc_den_id55[7:0] (cva6.sv:1375)', 206: 'D rvc_den_id55[15:8]', 207: 'D rvc_den_id55[23:16]', 208: 'D {^id55[29:15], ^id55[14:0], id55[29:24]} (cva6.sv:1378)',
          193: 'D', 194: 'D', 219: 'D', 220: 'D', 221: 'D', 222: 'D (wt_axi_adapter.sv:264 tag FSM)',
          'commit pc (scoreboard slot 0; stale after a flush)': 'D', 'trap-log mepc': 'D', 'trap-log tval': 'D',
          'rev_node_debug_ex': 'C 0 (capstone_sublet_life.sv)', 'rev_node_head_ex': 'C 0 (capstone_sublet_life.sv)',
          'rev_node_serving_idx_ex': 'C 0 (capstone_sublet_life.sv)'}
SINGLE = (192, 223, 209, 229, 195, 221, 220, 219, 225, 222, 204, 205, 206, 207, 208)   # 204-208: the R-43 refusal record (2026-11-25)   # the rtl lane's cut-short order (c7877d008be7), then the commit pc
SINGLE_REST = (193, 194, 255, 224, 226, 227, 228)
MULTI = (("commit pc (scoreboard slot 0; stale after a flush)", tuple(range(230, 238))), ("trap-log mepc", tuple(range(196, 204))),
         ("trap-log tval", (210, 211, 213, 214, 215, 216, 217, 218)), ("rev_node_debug_ex", tuple(range(241, 249))),
         ("rev_node_head_ex", (249, 250)), ("rev_node_serving_idx_ex", tuple(range(251, 255))))


def safe_order(cur, tgt):
    if tgt in AVOID: raise SystemExit(f"target {tgt} is a destructive aperture")
    bits = [b for b in range(8) if (cur ^ tgt) >> b & 1]
    for perm in itertools.permutations(bits):
        v, ok = cur, True
        for b in perm[:-1]:
            v ^= 1 << b
            if v in AVOID: ok = False; break
        if ok: return list(perm)
    raise SystemExit(f"no safe transit {cur} -> {tgt}")


def snapshot(console):
    cur = [sum((1 << b) for b in range(8) if console._switch_is(b))]
    def setsw(t):
        for b in safe_order(cur[0], t):
            console.set_switch(b, bool(t >> b & 1)); cur[0] ^= 1 << b
        time.sleep(1.2)
    def leds():
        st = console.latest(C.LISTEN.get("led_state", "led_state"))
        bits = ((st or {}).get("states") or []) if isinstance(st, dict) else []
        return sum((1 << i) for i, b in enumerate(bits) if b) if bits else None
    lines, unstable = [f"switches as found {cur[0]}"], []
    def rd(sw):
        setsw(sw); a = leds(); time.sleep(0.6); b = leds()
        if a != b: unstable.append((sw, a, b))
        return a
    try:
        for sw in SINGLE:
            v = rd(sw); lines.append(f"sw={sw} " + ("UNREAD" if v is None else f"0x{v:02x} {v:08b}") + f"  [{STATUS[sw]}]")
        for name, sws in MULTI[:1] + tuple((None, (sw,)) for sw in SINGLE_REST) + MULTI[1:]:
            if name is None:
                v = rd(sws[0]); lines.append(f"sw={sws[0]} " + ("UNREAD" if v is None else f"0x{v:02x} {v:08b}") + f"  [{STATUS[sws[0]]}]"); continue
            val, ok = 0, True
            for i, sw in enumerate(sws):
                v = rd(sw)
                if v is None: ok = False; break
                val |= v << (8 * i)
            lines.append(f"{name} (sw {sws[0]}..{sws[-1]}) " + (f"0x{val:0{2 * len(sws)}x}" if ok else "UNREAD") + f"  [{STATUS[name]}]")
        lines += [f"UNSTABLE sw={sw}: {a} then {b}" for sw, a, b in unstable]
    finally:
        setsw(0); lines.append("parked at 0")
    return lines
SILENCE = float(os.environ.get("LX_SILENCE_S", "1200"))


def log(m):
    line = f"[lx {time.strftime('%H:%M:%S')}] {m}"
    print(line, file=sys.stderr, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(line + "\n")


class StopFile(Exception):
    pass


def stopcheck(where):
    if (OUT / 'STOP').exists():
        log(f'STOP file seen {where}: stopping cleanly'); raise StopFile(where)


def nvbit(console, poll=8.0):
    end = time.time() + poll
    while True:
        with console._cond:
            v = (console._state.get("flash_state") or {}).get("nv_bitstream_name")
        if v is not None or time.time() >= end:
            return v
        time.sleep(0.5)


def fdt_initrdmem(data):
    """(count of device trees, list of initrdmem=(addr, size) found in the single tree's bytes)."""
    trees = []; i = data.find(b'\xd0\x0d\xfe\xed')
    while i >= 0:
        sz = struct.unpack('>I', data[i+4:i+8])[0]
        if 0x400 < sz < 0x100000:
            trees.append(data[i:i+sz])
        i = data.find(b'\xd0\x0d\xfe\xed', i + 4)
    if len(trees) != 1:
        return len(trees), []
    return 1, [(int(a, 0), int(b, 0)) for a, b in re.findall(rb'initrdmem=(0x[0-9a-fA-F]+|[0-9]+),(0x[0-9a-fA-F]+|[0-9]+)', trees[0])]


def initrd_gate(data):
    """None, or (path, bytes, sha, addr, store name). Raises SystemExit-free: returns 'STOP: ...' strings on refusal."""
    n, im = fdt_initrdmem(data)
    if not INITRD:
        if im:
            return f"HARD STOP: the firmware's DTB names initrdmem={im[0][0]:#x},{im[0][1]} but LX_INITRD is not set"
        return None
    parts = INITRD.rsplit(':', 2)
    if len(parts) != 3:
        return f"HARD STOP: LX_INITRD is not <path>:<sha256>:<addr>: {INITRD!r}"
    p, want, a = pathlib.Path(parts[0]), parts[1], int(parts[2], 0)
    if not p.is_file():
        return f"HARD STOP: initrd {p} does not exist"
    b = p.read_bytes(); h = hashlib.sha256(b).hexdigest()
    if h != want:
        return f"HARD STOP: initrd {p.name} sha256 {h[:16]} is not {want[:16]}"
    if n != 1:
        return f"HARD STOP: the firmware holds {n} device trees, not exactly one"
    if im != [(a, len(b))]:
        return f"HARD STOP: the DTB's initrdmem {[(hex(x), y) for x, y in im]} is not exactly [({a:#x}, {len(b)})] (this initrd)"
    return (p, b, h, a, "ir-" + h[:12] + ".bin")


def upload(console, name, path):
    for attempt in range(1, 4):
        try:
            t0 = time.time(); console.upload_boot_image(name, str(path)); log(f"upload {name} complete ({time.time() - t0:.0f} s)"); return True
        except Exception as e:
            log(f"upload {name} failed (attempt {attempt}): {e}")
            if not getattr(console.sio, "connected", False):
                try: console.connect(); time.sleep(1.0)
                except Exception as e2: log(f"reconnect failed: {e2}")
            time.sleep(3.0)
    return False


def main():
    data = IMG.read_bytes(); h = hashlib.sha256(data).hexdigest()
    if h != SHA:
        log(f"HARD STOP: {IMG.name} sha256 {h[:16]} is not {SHA[:16]}"); return 1
    name = "lx-" + h[:12] + ".bin"
    log(f"image {IMG.name} sha256 {h[:16]} ({len(data)} bytes) -> store name {name}")
    ir = initrd_gate(data)
    if isinstance(ir, str):
        log(ir); return 1
    if ir:
        log(f"initrd {ir[0].name} sha256 {ir[2][:16]} ({len(ir[1])} bytes) -> store name {ir[4]}, load at {ir[3]:#x}; the DTB's initrdmem matches")
    console = FpgaConsole(URL)
    console.connect()
    locked = False; rc = 1; start = None
    try:
        console.lock(); locked = True
        rb = nvbit(console)
        log(f"resident NV bitstream = {rb!r}")
        if rb != BITSTREAM:
            log(f"HARD STOP: resident is not {BITSTREAM!r}"); return 1
        stopcheck('before the upload')
        for attempt in range(1, 4):
            try:
                t0 = time.time(); console.upload_boot_image(name, str(IMG)); log(f"upload complete ({time.time() - t0:.0f} s)"); break
            except Exception as e:
                log(f"upload failed (attempt {attempt}): {e}")
                if not getattr(console.sio, "connected", False):
                    try: console.connect(); time.sleep(1.0)
                    except Exception as e2: log(f"reconnect failed: {e2}")
                time.sleep(3.0)
        else:
            log("HARD STOP: upload failed on every attempt"); return 1
        if ir and not upload(console, ir[4], ir[0]):
            log("HARD STOP: the initrd upload failed on every attempt"); return 1
        log("power-cycling")
        console.power(False); time.sleep(POWER_CYCLE_OFF)
        console.power(True); time.sleep(POWER_ON_SETTLE)
        P = C.GDB_PROMPT
        console.gdb_start()
        g0 = len(console.gdb_text)
        log("reset halt"); console.gdb_cmd("monitor reset halt", P, timeout=60.0); time.sleep(4.0)
        stopcheck("before the load"); log("load_image at 0x80000000"); t0 = time.time()
        console.gdb_cmd(f"monitor load_image images/{name} 0x80000000 bin", P, timeout=600.0)
        log(f"load complete ({time.time() - t0:.0f} s)")
        if ir:
            stopcheck("before the initrd load"); t0 = time.time()
            # ~130 KiB/s measured (P1, 19,566,088 B in 147 s); budget at 100 KiB/s plus a minute (perf/initrd).
            wo = console.gdb_cmd(f"monitor load_image images/{ir[4]} {ir[3]:#x} bin", P, timeout=60.0 + len(ir[1]) / (100 * 1024))
            m = re.search(r"(\d+) bytes written at address (0x[0-9a-fA-F]+)", wo or "")
            if not m or int(m.group(1)) != len(ir[1]) or int(m.group(2), 16) != ir[3]:
                log(f"HARD STOP: initrd load: expected {len(ir[1])} bytes at {ir[3]:#x}, OpenOCD said {m.group(0) if m else None!r}; no continue"); return 1
            log(f"initrd load complete ({time.time() - t0:.0f} s): {m.group(0)}")
        console.gdb_cmd("set $pc = 0x80000000", P); console.gdb_cmd("set $a0 = 0", P)
        start = len(console.uart_text)
        log("continue"); console._emit("gdb_input", text="continue\n")
        t_load = time.time(); deadline = t_load + BOUND; last = 0.0; lastp = 0.0; grow_n = 0; grow_t = time.time(); silent = False; stopped = False; out = ""; done_at = None
        while time.time() < deadline:
            t = console.uart_text; out = t[start:] if len(t) >= start else t
            if (OUT / 'STOP').exists():
                log('STOP file seen in the capture loop: stopping cleanly, the capture is written'); stopped = True; break
            if len(out) != grow_n:
                grow_n, grow_t = len(out), time.time()
            elif done_at is None and time.time() - grow_t >= SILENCE:
                silent = True; log(f"SILENCE: no new byte for {SILENCE:.0f} s (capture {grow_n} chars); wedge snapshot first, then the end of the run")
                try:
                    sl = snapshot(console); (OUT / 'snapshot.txt').write_text('\n'.join(sl) + '\n'); log(f'snapshot: {len(sl)} lines')
                except BaseException as e:
                    log(f'snapshot FAILED: {type(e).__name__}: {e}')
                t = console.uart_text; out = t[start:] if len(t) >= start else t
                break
            if done_at is None and "TRAPTEST: done" in out:
                done_at = time.time(); log("TRAPTEST: done seen; draining 20 s")
            if done_at is not None and time.time() - done_at >= 20.0:
                break
            if time.time() - lastp >= 30:
                (OUT / 'uart.partial.tmp').write_text(out); (OUT / 'uart.partial.tmp').rename(OUT / 'uart.partial.txt'); lastp = time.time()
            if time.time() - last > 60:
                log(f"  ... {len(out)} UART chars, {out.count('TRAPTEST:')} TRAPTEST lines"); last = time.time()
            time.sleep(1.0)
        (OUT / "uart.txt").write_text(out)
        (OUT / "gdb.txt").write_text(console.gdb_text[g0:])
        rc = 0 if done_at is not None else 3 if silent else 5 if stopped else 2
        log(f"end: {'TRAPTEST: done seen' if rc == 0 else f'SILENCE {SILENCE:.0f} s without a new byte' if silent else 'STOPPED by the STOP file' if stopped else f'BOUND {BOUND:.0f} s reached without TRAPTEST: done'}; {len(out)} chars")
        try: console.gdb_stop()
        except Exception: pass
        return rc
    except StopFile:
        return 4
    finally:
        if start is None:
            try: (OUT / "uart.txt").exists() or log("no capture (stopped before the continue)")
            except Exception: pass
        if not getattr(console.sio, "connected", False):
            try: console.connect(); time.sleep(1.0); log("reconnected for cleanup")
            except Exception as e: log(f"cleanup reconnect FAILED: {e} -- board may still be locked")
        for attempt in range(3):
            try: console.power(False); log("powered off"); break
            except Exception as e: log(f"power off err (try {attempt+1}): {e}"); time.sleep(2.0)
        if locked:
            for attempt in range(3):
                try: console.unlock(); log("unlocked"); break
                except Exception as e: log(f"unlock err (try {attempt+1}): {e}"); time.sleep(2.0)
        try: console.close()
        except Exception: pass


if __name__ == "__main__":
    sys.exit(main())
