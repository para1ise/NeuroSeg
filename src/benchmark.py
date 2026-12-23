"""Closed-loop HTTP benchmark on local BraTS cases."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import platform
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import httpx
import nibabel as nib
import numpy as np
import psutil


def load_pair(case: Path):
    pair = {}
    for modality in ("flair", "t1ce"):
        path = case / f"{case.name}_{modality}.nii.gz"
        pair[modality] = (path.name, path.read_bytes(), "application/gzip")
    return pair


def check_mask(response: httpx.Response, flair: Path) -> None:
    response.raise_for_status()
    mask = nib.Nifti1Image.from_bytes(gzip.decompress(response.content))
    reference = nib.load(flair)
    if (
        mask.shape != reference.shape
        or not np.allclose(mask.affine, reference.affine, rtol=0, atol=1e-5)
        or mask.get_data_dtype() != np.uint8
        or not np.isin(np.asarray(mask.dataobj), (0, 1, 2, 4)).all()
    ):
        raise ValueError(f"Unexpected result geometry or labels for {flair}")


def run_phase(client, pairs, concurrency, requests, process):
    sync = threading.Barrier(concurrency)
    done = threading.Event()
    rss = []

    def sample_rss():
        while not done.is_set():
            rss.append(process.memory_info().rss)
            done.wait(0.05)

    def send(worker):
        samples = []
        sync.wait()
        for index in range(worker, requests, concurrency):
            start = perf_counter()
            peak = None
            try:
                response = client.post("/predict", files=pairs[index % len(pairs)])
                status = str(response.status_code)
                if response.status_code == 200:
                    if not response.content.startswith(b"\x1f\x8b"):
                        status = "invalid_gzip"
                    elif "x-cuda-peak-allocated-bytes" in response.headers:
                        peak = int(response.headers["x-cuda-peak-allocated-bytes"])
            except httpx.RequestError as error:
                status = type(error).__name__
            samples.append((status, perf_counter() - start, peak))
        return samples

    monitor = threading.Thread(target=sample_rss)
    monitor.start()
    started = perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            samples = [
                sample for group in executor.map(send, range(concurrency)) for sample in group
            ]
        elapsed = perf_counter() - started
    finally:
        done.set()
        monitor.join()
    statuses = Counter(status for status, _, _ in samples)
    times = [latency * 1000 for status, latency, _ in samples if status == "200"]
    peaks = [peak for _, _, peak in samples if peak is not None]
    return {
        "concurrency": concurrency,
        "requests": requests,
        "duration_s": elapsed,
        "statuses": dict(statuses),
        "errors": requests - len(times),
        "successful_rps": len(times) / elapsed,
        "mean_ms": float(np.mean(times)) if times else None,
        **{f"p{q}_ms": float(np.percentile(times, q)) if times else None for q in (50, 95, 99)},
        "peak_server_rss_bytes": max(rss) if rss else None,
        "peak_cuda_allocated_bytes": max(peaks) if peaks else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--cases", nargs="+", type=Path, required=True)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--requests", type=int, default=24, help="Requests per concurrency level")
    parser.add_argument("--server-pid", type=int, required=True, help="Local Uvicorn worker PID")
    parser.add_argument("--artifact", type=Path, required=True, help="Artifact loaded on server")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(not 1 <= count <= args.requests for count in args.concurrency):
        parser.error("Expected 1 <= concurrency <= requests")

    process = psutil.Process(args.server_pid)
    pairs = [load_pair(case) for case in args.cases]
    with httpx.Client(base_url=args.url, timeout=180, trust_env=False) as client:
        ready = client.get("/ready")
        ready.raise_for_status()
        report = {
            "server": ready.json(),
            "artifact_sha256": hashlib.sha256(args.artifact.read_bytes()).hexdigest(),
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "physical_cores": psutil.cpu_count(logical=False),
                "logical_cpus": psutil.cpu_count(),
                "total_ram_bytes": psutil.virtual_memory().total,
                "packages": {
                    name: version(name)
                    for name in (
                        "torch",
                        "monai",
                        "numpy",
                        "nibabel",
                        "fastapi",
                        "uvicorn",
                        "httpx",
                    )
                },
            },
            "cases": [
                {
                    "id": case.name,
                    "compressed_inputs_bytes": sum(len(part[1]) for part in pair.values()),
                }
                for case, pair in zip(args.cases, pairs)
            ],
            "warmup_requests": len(pairs),
            "phases": [],
        }
        for case, pair in zip(args.cases, pairs):
            check_mask(client.post("/predict", files=pair), case / f"{case.name}_flair.nii.gz")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        for concurrency in args.concurrency:
            phase = run_phase(client, pairs, concurrency, args.requests, process)
            report["phases"].append(phase)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(phase), flush=True)


if __name__ == "__main__":
    main()
