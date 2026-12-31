"""stand-in for tools/vision_truth.py in the sweep tests: records its argv and whether the cell's server port still answers, exits 1 on FAKE_VT_FAIL"""
import argparse
import json
import os
import socket

ap = argparse.ArgumentParser()
ap.add_argument("--pack")
ap.add_argument("--device")
ap.add_argument("--npz")
ap.add_argument("--modes")
ap.add_argument("--gate", action="store_true")
ap.add_argument("--out")
a = ap.parse_args()
busy = True
try:
    socket.create_connection(("127.0.0.1", int(os.environ["FAKE_VT_PORT"])), timeout=0.5).close()
except OSError:
    busy = False
line = {"pack": a.pack, "device": a.device, "npz": a.npz, "gate": a.gate, "server_port_busy": busy, "pass": not os.environ.get("FAKE_VT_FAIL")}
open(a.out, "a").write(json.dumps(line) + "\n")
print(json.dumps(line))
raise SystemExit(1 if os.environ.get("FAKE_VT_FAIL") else 0)
