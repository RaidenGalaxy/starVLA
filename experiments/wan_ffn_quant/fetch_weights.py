"""Resume the pinned Wan download, verify it against the Hub, and start the CPU protocol."""

from __future__ import annotations

import argparse
import fcntl
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from urllib.parse import quote

import requests
from huggingface_hub import constants, snapshot_download

from experiments.infinitevl_quant.progress import atomic_json, file_sha256

from .design import MODEL_FILES, MODEL_ID, REVISION

CHUNK_BYTES = 32 * 1024 * 1024
DEFAULT_WORKERS = 12
ROUTES = ("modelscope", "modelscope_api", "huggingface")
CONFIG_FILES = (
    "model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json",
    "text_encoder/model.safetensors.index.json", "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors.index.json", "vae/config.json",
    "tokenizer/tokenizer_config.json", "tokenizer/tokenizer.json", "tokenizer/special_tokens_map.json",
    "tokenizer/spiece.model",
)


@dataclass(frozen=True)
class Chunk:
    start: int
    stop: int


@dataclass(frozen=True)
class Shard:
    name: str
    size: int
    digest: str

    def blob(self, root: Path) -> Path:
        return root / "blobs" / self.digest

    def prefix(self, root: Path) -> Path:
        return self.blob(root).with_suffix(".wan-modelscope.part")

    def chunk(self, root: Path, chunk: Chunk) -> Path:
        return self.blob(root).with_suffix(".wan-ranges") / f"{chunk.start}-{chunk.stop}"


def official_shards() -> list[Shard]:
    address = f"https://huggingface.co/api/models/{MODEL_ID}/revision/{REVISION}?blobs=true"
    last = None
    for attempt in range(5):
        try:
            response = requests.get(address, timeout=(15, 30))
            response.raise_for_status()
            meta = response.json()
            break
        except (requests.RequestException, ValueError) as error:
            last = type(error).__name__
            time.sleep(min(10, 2 ** attempt))
    else:
        raise RuntimeError(f"could not read official pinned revision metadata: {last}")
    if meta.get("sha") != REVISION:
        raise ValueError("Hub response does not identify the pinned revision")
    weights = [Shard(row["rfilename"], row["size"], row["lfs"]["sha256"])
               for row in meta["siblings"] if row["rfilename"].endswith(".safetensors")]
    if len(weights) != 9 or len({row.digest for row in weights}) != len(weights) or any(
        row.size <= 0 or not re.fullmatch(r"[0-9a-f]{64}", row.digest)
        or Path(row.name).parts[0] not in ("transformer", "text_encoder", "vae")
        or len(Path(row.name).parts) != 2 for row in weights
    ):
        raise ValueError("unexpected Wan weight manifest")
    return weights


def ranges(size: int, prefix: int, *, chunk_bytes: int = CHUNK_BYTES) -> tuple[Chunk, ...]:
    if not 0 <= prefix <= size or chunk_bytes <= 0:
        raise ValueError("invalid persisted range prefix")
    return tuple(Chunk(start, min(start + chunk_bytes, size)) for start in range(prefix, size, chunk_bytes))


def url_for(shard: Shard, route: str) -> str:
    if route == "modelscope":
        return f"https://modelscope.cn/models/{MODEL_ID}/resolve/master/{shard.name}"
    if route == "modelscope_api":
        address = f"https://modelscope.cn/api/v1/models/{MODEL_ID}/repo?Revision=master"
        return f"{address}&FilePath={quote(shard.name, safe='')}"
    return f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{shard.name}"


def fetch_range(session: requests.Session, url: str, path: Path, start: int, stop: int, total: int) -> None:
    desired = f"bytes={start}-{stop - 1}"
    with session.get(url, headers={"Range": desired, "Accept-Encoding": "identity"},
                     stream=True, timeout=(15, 25)) as response:
        if response.status_code != 206:
            raise OSError(f"expected partial content, received HTTP {response.status_code}")
        actual = response.headers.get("Content-Range")
        expected = f"bytes {start}-{stop - 1}/{total}"
        if actual != expected or response.headers.get("Content-Encoding", "identity") != "identity":
            raise OSError("server returned an unexpected byte range or encoding")
        remaining = stop - start
        with path.open("ab", buffering=0) as output:
            for block in response.iter_content(256 * 1024):
                if len(block) > remaining:
                    raise OSError("server returned more bytes than requested")
                output.write(block)
                remaining -= len(block)
        if remaining:
            raise OSError(f"response ended with {remaining} bytes still missing")


def fetch_chunk(root: Path, shard: Shard, section: Chunk, sources: tuple[str, ...]) -> None:
    path = shard.chunk(root, section)
    path.parent.mkdir(parents=True, exist_ok=True)
    route = 0
    failures = 0
    while failures < 15:
        size = path.stat().st_size if path.is_file() else 0
        start = section.start + size
        if start == section.stop:
            return
        if start > section.stop:
            raise ValueError(f"oversized range cache for {shard.name}")
        name = sources[route % len(sources)]
        try:
            with requests.Session() as session:
                session.trust_env = name == "huggingface"
                fetch_range(session, url_for(shard, name), path, start, section.stop, shard.size)
            return
        except (requests.RequestException, OSError) as error:
            progressed = path.is_file() and path.stat().st_size > size
            failures = 0 if progressed else failures + 1
            route += 1
            # Do not include signed redirect URLs from a failed HTTP request in logs.
            reason = type(error).__name__ if isinstance(error, requests.RequestException) else str(error)
            print(f"retry {shard.name} offset {start}: {name}, {reason}", flush=True)
            time.sleep(min(30, 2 ** min(failures, 5)))
    raise RuntimeError(f"no progress after {failures} attempts at {shard.name} offset {start}")


def install(root: Path, shard: Shard, sections: tuple[Chunk, ...]) -> None:
    blob = shard.blob(root)
    prefix = shard.prefix(root)
    if not blob.exists():
        assembled = blob.with_suffix(".wan-assembled")
        prefixes = [prefix] if prefix.is_file() else []
        inputs = [*prefixes, *(shard.chunk(root, section) for section in sections)]
        with assembled.open("wb") as destination:
            for path in inputs:
                with path.open("rb") as source:
                    shutil.copyfileobj(source, destination, 8 * 1024 * 1024)
        if assembled.stat().st_size != shard.size or file_sha256(assembled) != shard.digest:
            raise ValueError(f"assembled shard failed official SHA-256 or size validation: {shard.name}")
        assembled.replace(blob)
        for path in inputs:
            path.unlink()
    elif blob.stat().st_size != shard.size or file_sha256(blob) != shard.digest:
        raise ValueError(f"existing shard failed official SHA-256 or size validation: {shard.name}")
    target = root / "snapshots" / REVISION / shard.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        target.symlink_to(os.path.relpath(blob, target.parent))
    if target.resolve() != blob.resolve():
        raise ValueError(f"unexpected pinned snapshot link: {shard.name}")
    print(f"verified {shard.name} SHA-256 {shard.digest}", flush=True)


def download(root: Path, shards: list[Shard], status: Path, workers: int) -> None:
    pending = {}
    verified = set()
    downloaded = {}
    prefixes = {}
    for shard in shards:
        if shard.blob(root).is_file():
            install(root, shard, ())
            verified.add(shard.name)
            downloaded[shard.name] = shard.size
            continue
        prefix = shard.prefix(root)
        prefix_bytes = prefix.stat().st_size if prefix.is_file() else 0
        prefixes[shard] = prefix_bytes
        sections = ranges(shard.size, prefix_bytes)
        pending[shard] = sections
        cached = sum(min(shard.chunk(root, part).stat().st_size, part.stop - part.start)
                     for part in sections if shard.chunk(root, part).is_file())
        downloaded[shard.name] = prefix_bytes + cached
        print(f"resume {shard.name} from {prefix_bytes:,}, reusable range bytes {cached:,}", flush=True)
    state = {"stage": "downloading", "pid": os.getpid(), "revision": REVISION,
             "weight_bytes": sum(s.size for s in shards)}

    def update() -> None:
        atomic_json(status, state | {"downloaded_bytes": sum(downloaded.values()), "files": downloaded,
                                    "verified_shards": sorted(verified), "updated_unix": time.time()})

    update()
    outstanding = {shard: len(parts) for shard, parts in pending.items()}
    for shard in pending:
        if not outstanding[shard]:
            install(root, shard, ())
            verified.add(shard.name)
    jobs = [[(shard, part) for part in parts] for shard, parts in pending.items()]
    interleaved = (job for batch in zip_longest(*jobs) for job in batch if job is not None)
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        tasks = {executor.submit(fetch_chunk, root, shard, part, ROUTES): (shard, part) for shard, part in interleaved}
        for task in as_completed(tasks):
            shard, part = tasks[task]
            try:
                task.result()
                outstanding[shard] -= 1
                downloaded[shard.name] = prefixes[shard] + sum(
                    min(shard.chunk(root, section).stat().st_size, section.stop - section.start)
                    for section in pending[shard] if shard.chunk(root, section).is_file()
                )
                if outstanding[shard] == 0:
                    install(root, shard, pending[shard])
                    downloaded[shard.name] = shard.size
                    verified.add(shard.name)
            except (ValueError, OSError, RuntimeError) as error:
                errors.append(f"{shard.name}@{part.start}: {error}")
            update()
    if errors:
        atomic_json(status, state | {
            "stage": "download_failed", "errors": errors, "verified_shards": sorted(verified),
            "downloaded_bytes": sum(downloaded.values()),
        })
        raise RuntimeError("one or more Wan ranges still need repair; completed ranges were retained")


def ensure_config(root: Path) -> None:
    pinned = root / "snapshots" / REVISION
    if all((pinned / name).is_file() for name in CONFIG_FILES):
        return
    snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=[
        pattern.replace("/*", "/*.json") if pattern not in ("model_index.json", "tokenizer/*") else pattern
        for pattern in MODEL_FILES
    ])
    missing = [name for name in CONFIG_FILES if not (pinned / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Wan snapshot metadata still missing: {missing}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/wan_ffn_quant_v1"))
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    root = Path(constants.HF_HUB_CACHE) / f"models--{MODEL_ID.replace('/', '--')}"
    root.mkdir(parents=True, exist_ok=True)
    output = args.output_dir.resolve()
    status = output / "runtime" / "launch_status.json"
    with (root / ".wan-fetch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"a Wan download already owns {root}")
        shards = official_shards()
        download(root, shards, status, args.workers)
        ensure_config(root)
        size = sum(s.size for s in shards)
        atomic_json(status, {
            "stage": "weights_verified" if args.download_only else "experiment_started",
            "revision": REVISION, "pid": os.getpid(), "verified_shards": [s.name for s in shards],
            "downloaded_bytes": size, "weight_bytes": size,
        })
    if not args.download_only:
        run = [sys.executable, "-u", "-m", "experiments.wan_ffn_quant.run_cpu_protocol", "--stage", "all",
               "--output-dir", str(output), "--threads", "16", "--deadline-hours", "120", "--offline"]
        if (output / "registration.json").is_file():
            run.append("--resume")
        os.execv(sys.executable, run)


if __name__ == "__main__":
    main()
