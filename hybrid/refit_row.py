"""Fine-tune the exported 3x3 row head on synthetic strips. No evaluation images or signal files."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rowgen


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def decode(y):
    return (y * np.arange(y.shape[0])[:, None]).sum(0) / np.maximum(y.sum(0), 1e-7)


def data(a):
    if os.environ.get("ECG_BANK"):
        raise ValueError("Synthetic-only run needs an unset ECG_BANK")
    cv2.setNumThreads(1)
    model = onnx.load(a.row)
    layer = model.graph.node[-1]
    assert layer.op_type == "Conv"
    params = {p.name: numpy_helper.to_array(p) for p in model.graph.initializer}
    W, b = [params[n] for n in layer.input[1:]]
    assert W.shape == (1, 16, 3, 3)
    model.graph.output.append(
        onnx.helper.make_tensor_value_info(layer.input[0], onnx.TensorProto.FLOAT, [1, 16, 512, 320])
    )
    so = ort.SessionOptions()
    so.intra_op_num_threads = 3
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    sess = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
    a.work.mkdir(exist_ok=True, parents=True)
    np.savez(a.work / "start.npz", w=W, b=b, model=sha(a.row))
    for phase, total, seed in [("train", 192, 76000), ("dev", 32, 81000), ("holdout", 64, 91000)]:
        for idx in range(total):
            dst = a.work / f"{phase}-{idx:03d}.npz"
            rng = np.random.default_rng(seed + idx)
            im, y = rowgen.sample(rng, size=512, width=160, xup=2)
            if idx % 6 == 1:
                im = cv2.GaussianBlur(im, (9, 9), 1.75)
            if idx % 6 == 2:
                im = np.round(255 - (255 - im) * rng.uniform(0.18, 0.55)).astype(np.uint8)
            if idx % 6 == 3:
                im = cv2.resize(
                    cv2.resize(im, (108, 171), interpolation=cv2.INTER_AREA), (320, 512), interpolation=cv2.INTER_LINEAR
                )
            x = im[:, :, ::-1].astype("float32").transpose(2, 0, 1)[None] / 255.0
            logit, z = sess.run(None, {"x": x})
            np.savez(dst, feat=z[0].astype("float16"), lab=y.astype("float16"))
            if idx % 16 == 0:
                print(phase, idx, round(float(np.mean(logit[0, 0].max(0) > -0.847)), 3), flush=True)
    print("features complete")


def export(a):
    meta = json.loads(a.adapter.read_text())
    if sha(a.row) != meta["base_sha256"]:
        raise ValueError("Unexpected base model")
    m = onnx.load(a.row)
    last = m.graph.node[-1]
    tensors = {t.name: t for t in m.graph.initializer}
    for name, diff in zip(last.input[1:], ("dw", "db"), strict=True):
        t = tensors[name]
        arr = numpy_helper.to_array(t).copy()
        arr += np.asarray(meta[diff], dtype=np.float32).reshape(arr.shape)
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite parameters")
        t.CopyFrom(numpy_helper.from_array(arr, name))
    onnx.checker.check_model(m)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    onnx.save(m, a.out)
    old = json.loads(a.row.with_suffix(".json").read_text())
    old["synthetic_refit"] = {"adapter": sha(a.adapter), "base": sha(a.row), "layers": 1}
    a.out.with_suffix(".json").write_text(json.dumps(old, sort_keys=True))
    print(sha(a.out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("data", "fit", "export"))
    parser.add_argument("--row", type=Path, default=Path("models/row.onnx"))
    parser.add_argument("--work", type=Path, default=Path("features"))
    parser.add_argument("--adapter", type=Path, default=Path(__file__).with_name("row_delta.json"))
    parser.add_argument("--out", type=Path, default=Path("candidate/row.onnx"))
    args = parser.parse_args()
    if args.action == "data":
        data(args)
    elif args.action == "export":
        export(args)
    else:
        from fit_head import fit

        fit(args)
