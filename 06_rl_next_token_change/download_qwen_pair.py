"""Download a pinned, public Qwen3 checkpoint pair without executing remote code."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
PAIRS = [
    {
        "repo": "Qwen/Qwen3-0.6B",
        "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
        "directory": "models/qwen3_06b_before",
        "files": ["README.md", "LICENSE", "config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "merges.txt", "vocab.json", "model.safetensors"],
    },
    {
        "repo": "cmpatino/qwen-grpo-r5",
        "revision": "06c0dac913ec3ca17e3a6418c136be7bf8fcedb8",
        "directory": "models/qwen3_06b_after",
        "files": ["README.md", "config.json", "generation_config.json", "tokenizer_config.json", "chat_template.jinja", "tokenizer.json", "model.safetensors"],
    },
]


def download_one(pair, name):
    directory = ROOT / pair["directory"]
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / name
    partial = target.with_name(target.name + ".part")
    url = f'https://huggingface.co/{pair["repo"]}/resolve/{pair["revision"]}/{name}'
    started = time.monotonic()
    request = urllib.request.Request(url, headers={"User-Agent": "llm-checkpoint-comparison/1.0"})
    digest = hashlib.sha256()
    count = 0
    last_progress = 0
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as stream:
        expected = response.headers.get("Content-Length")
        while chunk := response.read(4 * 1024 * 1024):
            stream.write(chunk)
            digest.update(chunk)
            count += len(chunk)
            if count - last_progress >= 256 * 1024 * 1024:
                print(json.dumps({"status": "progress", "repo": pair["repo"], "file": name, "bytes": count, "seconds": round(time.monotonic() - started, 1)}), flush=True)
                last_progress = count
    if expected is not None and count != int(expected):
        raise RuntimeError(f"Incomplete file {target}: got {count}, expected {expected}")
    partial.replace(target)
    result = {"repo": pair["repo"], "revision": pair["revision"], "file": name, "path": str(target.relative_to(ROOT)), "source_url": url, "bytes": count, "sha256": digest.hexdigest()}
    print(json.dumps({"status": "complete", **result, "seconds": round(time.monotonic() - started, 1)}), flush=True)
    return result


def main():
    # Two independent checkpoint streams. Fetch small metadata before weights so
    # tokenizer/config inspection can proceed while the checkpoint is transferring.
    records = []
    def download_pair(pair):
        return [download_one(pair, name) for name in pair["files"]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(download_pair, PAIRS):
            records.extend(result)
    manifest = {
        "downloaded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint_pairs": PAIRS,
        "note": "Qwen3-0.6B chat template is stored in tokenizer_config.json; the RL checkpoint also provides chat_template.jinja. No remote code was executed.",
        "files": records,
    }
    output = ROOT / "models" / "qwen3_06b_manifest.json"
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"status": "all_complete", "manifest": str(output), "files": len(records), "bytes": sum(r["bytes"] for r in records)}), flush=True)


if __name__ == "__main__":
    main()
