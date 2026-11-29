"""Evaluation pods on RunPod (REST API v2): a network volume with the datasets, CPU pods that
mount it, model upload, follow and terminate. Used by .github/workflows/pod-eval.yml.

    python hybrid/gpu/runpod_v2.py volume                 # prints volume_id=..., data_center=...
    python hybrid/gpu/runpod_v2.py cpu-start               # prints pod_id=... (VOLUME_ID, DATA_CENTER, JOB, ...)
    python hybrid/gpu/runpod_v2.py put FILE [FILE ...]     # sends files to the pod's /workspace/in
    python hybrid/gpu/runpod_v2.py stop                    # terminates POD_ID

The volume (VOLUME_NAME, default ecgdig-data3, VOLUME_GB) is created once in the first data center
of DATA_CENTERS that accepts it and is reused; the datasets on it are downloaded once (PM-ECG-ID
from Zenodo, the Kaggle training records) and never leave it: the pod's HTTP port serves only its
per-run output folder (logs, results.json, report.md). Never prints a pod's environment.
Standard library only.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.runpod.io/v2"
# The RunPod PyTorch image. Tried python:3.11-bookworm on Nov 20: the Kaggle archive answers 404 to
# pods on that image in every data center (dc-probe runs 44772888742 and 44774777374), and the
# pods that "did not start" the day before were the EUR-IS-1 proxy outage, not the image size.
IMAGE = os.environ.get("CPU_IMAGE", "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04")
# ecgdig-data (EUR-IS-1) stopped answering: pods with it mounted gave 404/520 through the proxy
# for hours on Nov 19-20 while pods there without it answered. The data volume is now
# ecgdig-data2, created in the first data center below that accepts it (CPU pods, the proxy and
# the Kaggle archive all worked in EU-RO-1 on Nov 20, dc-probe 44774777374).
# Nov 26: pods in EU-RO-1 stopped answering through the proxy, with or without ecgdig-data2 mounted
# (env-check 45899861399, 45906947336; dc-probe 45908147885: EU-CZ-1, US-KS-2 and EUR-IS-1 fine).
# ecgdig-data (EUR-IS-1) mounted still did not answer (env-check 45918125712, cancelled at 26 min),
# so the data volume is now ecgdig-data3, created in the first data center below that accepts it;
# ecgdig-data2 keeps its caches for when EU-RO-1 returns (VOLUME_NAME=ecgdig-data2).
DATA_CENTERS = os.environ.get("DATA_CENTERS", "EU-CZ-1,US-KS-2,EUR-IS-1").split(",")
NAME = "ecgdig-eval-" + os.environ.get("GITHUB_RUN_ID", "local") + "-" + os.environ.get("SHARD", "0")
MAX_USD_H = float(os.environ.get("MAX_USD_H", "1.2"))
CPU_DCS = os.environ.get("CPU_DCS", "EU-RO-1,EU-SE-1,EUR-NO-1,EU-CZ-1,CA-MTL-3,US-KS-2,US-GA-1,US-TX-3,EUR-IS-1").split(
    ","
)


def call(method, path, body=None, timeout=60):
    key = os.environ.get("RUNPOD_API_KEY", "").strip().strip("\"'")
    if not key:
        sys.exit("RUNPOD_API_KEY is not set")
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        API + path,
        data=data,
        method=method,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "ecgdig-eval"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            txt = r.read().decode()
            return r.status, (json.loads(txt) if txt else {})
    except urllib.error.HTTPError as e:
        txt = e.read().decode()[:400]
        return e.code, {"error": txt}


def out(k, v):
    print(f"{k}={v}")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"{k}={v}\n")


def volume():
    name = os.environ.get("VOLUME_NAME", "ecgdig-data3")
    s, d = call("GET", "/network-volumes")
    for v in d.get("networkVolumes", []):
        if v.get("name") == name:
            print(
                f"volume {v['id']} {v.get('size')} GB in {v.get('dataCenter') or v.get('dataCenterId')}",
                file=sys.stderr,
            )
            out("volume_id", v["id"])
            out("data_center", v.get("dataCenter") or v.get("dataCenterId"))
            return
    if os.environ.get("VOLUME_NO_CREATE"):  # a name given by hand: a typo must not create a volume
        sys.exit(f"no volume named {name}")
    size = int(os.environ.get("VOLUME_GB", "40"))
    for dc in DATA_CENTERS:
        s, d = call("POST", "/network-volumes", {"name": name, "size": size, "dataCenter": dc})
        if s in (200, 201) and d.get("id"):
            print(f"created volume {d['id']} ({size} GB) in {dc}", file=sys.stderr)
            out("volume_id", d["id"])
            out("data_center", dc)
            return
        print(f"{dc}: {s} {d.get('error', '')[:200]}", file=sys.stderr)
    sys.exit("no data center accepted the volume")


def balance_guard(vcpu):
    """RunPod stops every pod when the balance reaches 0 (an evaluation pod never came up and a
    training was cut that way): refuse a pod the balance cannot pay for, with a reserve for the
    pods already running (BALANCE_RESERVE USD)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import runpod_ctl

    bal = float(runpod_ctl.gql("query { myself { clientBalance } }")["myself"].get("clientBalance") or 0)
    need = float(os.environ.get("MAX_HOURS", "3")) * min(MAX_USD_H, 0.04 * vcpu) + float(
        os.environ.get("BALANCE_RESERVE", "2")
    )
    print(f"RunPod balance {bal:.2f} USD, this pod may need {need:.2f} USD with the reserve", file=sys.stderr)
    if bal < need:
        sys.exit(f"RunPod balance {bal:.2f} USD is below {need:.2f} USD: add funds")


def cpu_start():
    # without a volume (VOLUME_ID empty) the pod runs in any data center but EXCLUDE_DCS and keeps
    # the data on its container disk: since ~15:20 UTC on Nov 19 no pod in EUR-IS-1, the volume's
    # data center, answered through the RunPod HTTP proxy (404/502/520 for hours)
    vol, dc = os.environ.get("VOLUME_ID", ""), os.environ.get("DATA_CENTER", "")
    balance_guard(int(os.environ.get("VCPU", "32")))
    run_dir = f"/workspace/runs/{os.environ.get('GITHUB_RUN_ID', 'local')}-{os.environ.get('SHARD', '0')}"
    env = {
        "REF": os.environ["REF"],
        "JOB": os.environ["JOB"],
        "MAX_HOURS": os.environ.get("MAX_HOURS", "3"),
        "CPU_ONLY": "1",
        "OUT_DIR": run_dir + "/out",
        "REPO_DIR": "/root/repo",
        "UPLOAD_TOKEN": os.environ["UPLOAD_TOKEN"],
        "IN_DIR": run_dir + "/in",
    }
    for k in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME"):  # only when the run asks for Kaggle data
        if os.environ.get(k):
            env[k] = os.environ[k]
    args = (
        "bash -c 'curl -fsSL https://raw.githubusercontent.com/fmenegui/ecg-classic/"
        "${REF}/hybrid/gpu/pod.sh -o /pod.sh && bash /pod.sh'"
    )
    vcpu = int(os.environ.get("VCPU", "32"))
    t_end = time.time() + 60 * float(os.environ.get("WAIT_MIN", "30"))
    t_queue = time.time() + 60 * float(os.environ.get("QUEUE_MIN", "150"))
    last = None
    while True:
        for flavor in ("cpu5c", "cpu3c", "cpu5g", "cpu3g"):
            body = {
                "name": NAME,
                "image": IMAGE,
                "cpu": {"id": flavor, "vcpuCount": vcpu},
                # container disk cap: 10 GB per vCPU on cpu3*, 15 on cpu5* (2 vCPU: 20 GB)
                "disk": min(40, 10 * vcpu),
                "cloud": "SECURE",
                "ports": ["8000/http"],
                "env": env,
                "args": args,
            }
            if vol:
                body.update(dataCenterIds=[dc], mounts={"network": [{"volumeId": vol, "path": "/workspace"}]})
            else:
                excl = set(os.environ.get("EXCLUDE_DCS", "EUR-IS-1").split(","))
                body["dataCenterIds"] = [d_ for d_ in CPU_DCS if d_ not in excl]
            s, d = call("POST", "/pods", body)
            if s == 400 and not vol and "ata" in str(d.get("detail") or d.get("error") or "") and "enter" in str(d):
                body.pop("dataCenterIds", None)  # a data center id the API does not know: any one
                s, d = call("POST", "/pods", body)
            if s in (200, 201) and d.get("id"):
                cost = float(d.get("cost") or 0)
                if cost > MAX_USD_H:
                    call("DELETE", f"/pods/{d['id']}")
                    print(f"{flavor} x{vcpu}: {cost} USD/h above {MAX_USD_H}, terminated", file=sys.stderr)
                    continue
                print(
                    f"started {d['id']} {flavor} x{vcpu} vCPU in {d.get('dataCenterId') or dc or 'any'}, "
                    f"{cost} USD/h{'' if vol else ', no volume'}",
                    file=sys.stderr,
                )
                out("pod_id", d["id"])
                print(f"::notice title=pod::{d['id']} {flavor}", flush=True)
                return
            last = f"{flavor}: {s} {str(d.get('error', '') or d.get('detail', ''))[:200]}"
            print(last, file=sys.stderr)
            if "concurrent vCPUs" in str(d):
                # the account allows 64 vCPU at once: other evaluations are running, so wait for
                # them (up to QUEUE_MIN) instead of failing after WAIT_MIN
                t_end = max(t_end, t_queue)
                break
        if time.time() > t_end:
            sys.exit(f"no CPU pod in {dc or 'any data center'}: {last}")
        time.sleep(120)


CHUNK = 16 << 20  # the proxy failed (502) on ~100 MB bodies: large files go in 16 MB chunks


def put(files):
    base = f"https://{os.environ['POD_ID']}-8000.proxy.runpod.net"
    tok = os.environ["UPLOAD_TOKEN"]
    pieces = []
    for f in files:
        p = Path(f)
        data = p.read_bytes()
        if len(data) <= CHUNK:
            pieces.append((p.name, data))
        else:
            n = (len(data) + CHUNK - 1) // CHUNK
            pieces += [(f"{p.name}.c{k:03d}of{n:03d}", data[k * CHUNK : (k + 1) * CHUNK]) for k in range(n)]
    for name, data in pieces:
        tries = int(os.environ.get("PUT_TRIES", "120"))
        for i in range(tries):  # the pod may still be booting (image pull: up to ~1 h)
            try:
                req = urllib.request.Request(
                    f"{base}/in/{name}",
                    data=data,
                    method="PUT",
                    headers={"X-Upload-Token": tok, "User-Agent": "ecgdig-eval"},
                )
                with urllib.request.urlopen(req, timeout=600) as r:
                    print(f"sent {name} ({len(data) // 1_000_000} MB): {r.status}", flush=True)
                    break
            except Exception as e:  # noqa: BLE001
                if i % 10 == 0:
                    print(f"send {name}, attempt {i}: {e}", flush=True)
                if i == tries - 1:
                    try:  # what the pod says, if its server answers at all
                        with urllib.request.urlopen(
                            urllib.request.Request(f"{base}/log.txt", headers={"User-Agent": "ecgdig-eval"}), timeout=60
                        ) as r:
                            print("pod log:", r.read().decode(errors="replace")[-3000:], flush=True)
                    except Exception as e2:  # noqa: BLE001
                        print(f"pod log not reachable either: {e2}", flush=True)
                    sys.exit(f"could not send {name}: {e}")
                time.sleep(30)


def stop():
    pid = os.environ.get("POD_ID")
    if pid:
        s, _ = call("DELETE", f"/pods/{pid}")
        print(f"terminate {pid}: {s}")
    s, d = call("GET", "/pods")  # this run's other pods, by name (the environment is never printed)
    for p in d.get("pods", []):
        if p.get("name") == NAME and p.get("id") != pid:
            s2, _ = call("DELETE", f"/pods/{p['id']}")
            print(f"terminate {p['id']}: {s2}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"volume": volume, "cpu-start": cpu_start, "stop": stop}.get(cmd, lambda: put(sys.argv[2:]))()
