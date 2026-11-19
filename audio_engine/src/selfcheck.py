"""Quick environment check for the audio-engine container.

    python selfcheck.py            # fast checks
    python selfcheck.py --mlflow   # also logs a test run + artifact to MLflow
"""
from __future__ import annotations

import argparse
import importlib
import tempfile
import urllib.request
from pathlib import Path

import config

failures = 0


def check(name, fn):
    global failures
    try:
        detail = fn()
        print(f"[ OK ] {name}" + (f": {detail}" if detail else ""))
    except Exception as exc:  # noqa: BLE001 - we want to report anything
        failures += 1
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")


def data_dirs():
    out = []
    for d in (config.PHYSIONET_DIR, config.PASCAL_DIR):
        assert d.is_dir(), f"missing {d}"
        out.append(f"{d.name}: {sorted(p.name for p in d.iterdir())[:8]}")
    return " | ".join(out)


def artifacts_writable():
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=config.ARTIFACTS_DIR):
        pass
    return str(config.ARTIFACTS_DIR)


def imports():
    mods = ["numpy", "pandas", "scipy", "sklearn", "librosa", "soundfile",
            "matplotlib", "mlflow", "onnx", "onnxruntime", "skl2onnx", "fastapi"]
    for m in mods:
        importlib.import_module(m)
    return f"{len(mods)} modules"


def load_one_wav():
    import librosa

    wav = next(config.PASCAL_DIR.rglob("*.wav"), None) or next(
        config.PHYSIONET_DIR.rglob("*.wav"))
    y, sr = librosa.load(wav, sr=config.SAMPLE_RATE)
    assert sr == config.SAMPLE_RATE
    return f"{wav.name} -> {len(y)} samples @ {sr} Hz"


def mlflow_server():
    import mlflow

    url = config.MLFLOW_TRACKING_URI
    health = urllib.request.urlopen(f"{url}/health", timeout=5).read().decode()
    try:
        server = urllib.request.urlopen(f"{url}/version", timeout=5).read().decode()
    except Exception:  # noqa: BLE001
        server = "unknown"
    return f"health={health.strip()}, server={server}, client={mlflow.__version__}"


def mlflow_roundtrip():
    import mlflow

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment("smoke-test")
    with mlflow.start_run(run_name="selfcheck"):
        mlflow.log_param("ok", 1)
        mlflow.log_metric("m", 0.5)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hello.txt"
            p.write_text("hi")
            mlflow.log_artifact(str(p))
    return "run + artifact logged (see http://localhost:5000)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlflow", action="store_true", help="also test a full MLflow run")
    args = ap.parse_args()

    check("data folders", data_dirs)
    check("artifacts writable", artifacts_writable)
    check("python imports", imports)
    check("load wav @ 2000 Hz", load_one_wav)
    check("mlflow server", mlflow_server)
    if args.mlflow:
        check("mlflow round trip", mlflow_roundtrip)

    print("\nALL GOOD" if not failures else f"\n{failures} check(s) failed")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()