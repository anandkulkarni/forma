"""Fetch the author's IAM release and prepare the official line-recognition task.

Archive names, sizes and checksums are from https://zenodo.org/records/19003721.
The data is licensed CC BY-NC 4.0. Do not include it in a source distribution.
"""

import argparse
import hashlib
import os
import re
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://zenodo.org/api/records/19003721/files/"
TASK = "largeWriterIndependentTextLineRecognitionTask"
FILES = {
    "ascii.tar": (7802880, "4366cb72830097d777fed90fa4d0fb73b90608684a7ca629dfc28b8229fd7855"),
    TASK + ".zip": (23417, "2c8b868d1b496fdae2358134c6be9e04b21f756d714d7209890ca90e762dfdc3"),
    "lines.tar": (683448320, "c4851f568bafcc95817a82da575046d58ce0eeb3e961d4507460ff7eb57a2348"),
}
SPLITS = {
    "train": "trainset",
    "validation": "validationset1",
    "validation2": "validationset2",
    "test": "testset",
}
LINE_ID = re.compile(r"[a-z]\d{2}-\d{3}[a-z]?-\d{2}", re.ASCII)


def fetch(root, name, output):
    size, digest = FILES[name]
    path = root / name
    if path.exists():
        with path.open("rb") as stream:
            if (
                path.stat().st_size == size
                and hashlib.file_digest(stream, "sha256").hexdigest() == digest
            ):
                return path
        raise ValueError(f"Incorrect size or checksum for {name}. Move it aside before retrying.")
    output(f"Downloading {name} ({size:,} bytes) from Zenodo")
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as dest:
        tmp = Path(dest.name)
    try:
        check = hashlib.sha256()
        with (
            urllib.request.urlopen(BASE + name + "/content", timeout=120) as source,
            tmp.open("wb") as out,
        ):
            while chunk := source.read(1024 * 1024):
                if out.tell() + len(chunk) > size:
                    raise ValueError(f"Unexpected download size for {name}")
                check.update(chunk)
                out.write(chunk)
        if tmp.stat().st_size != size or check.hexdigest() != digest:
            raise ValueError(f"Incomplete or corrupt IAM download for {name}")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def task_labels(metadata, task):
    with tarfile.open(metadata, "r:") as data:
        text = data.extractfile("lines.txt").read().decode("ascii")
    labels = {}
    for row in text.splitlines():
        if not row or row.startswith("#"):
            continue
        # 'err' describes word segmentation. The full line transcription remains valid.
        fields = row.split(maxsplit=8)
        labels[fields[0]] = fields[8].replace("|", " ")
    splits, seen = {}, set()
    with zipfile.ZipFile(task) as data:
        for split, part in SPLITS.items():
            ids = data.read(f"{TASK}/{part}.txt").decode("ascii").splitlines()
            for key in ids:
                if not LINE_ID.fullmatch(key) or key in seen or key not in labels:
                    raise ValueError(f"Invalid or duplicate line in {part}")
                seen.add(key)
            splits[split] = [(key, labels[key]) for key in ids]
    return splits


def unpack(root, metadata, task, images):
    splits = task_labels(metadata, task)
    folder = root / "lines"
    folder.mkdir(exist_ok=True)
    if folder.is_symlink() or folder.resolve().parent != root.resolve():
        raise ValueError("Use a local directory for IAM lines")
    needed = {key for pairs in splits.values() for key, _ in pairs}
    # Never use archive paths as destinations. Only validated split IDs become filenames.
    with tarfile.open(images, "r|") as data:
        for entry in data:
            key = Path(entry.name).stem
            if key not in needed or not entry.name.endswith(".png") or not entry.isfile():
                continue
            if not 0 < entry.size <= 8 * 1024 * 1024:
                raise ValueError(f"Invalid line size for {key}")
            raw = data.extractfile(entry).read()
            if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError(f"Invalid PNG for {key}")
            dest = folder / (key + ".png")
            if dest.is_symlink():
                raise ValueError(f"Unexpected link for {key}")
            if not dest.exists() or dest.read_bytes() != raw:
                with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
                    tmp.write(raw)
                os.replace(tmp.name, dest)
            needed.remove(key)
    if needed:
        raise ValueError(f"Missing {len(needed)} IAM images")
    for split, pairs in splits.items():
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=root, delete=False) as tmp:
            tmp.writelines(f"{key}\t{text}\n" for key, text in pairs)
        os.replace(tmp.name, root / (split + ".tsv"))
    return {split: len(pairs) for split, pairs in splits.items()}


def prepare(folder, output=print):
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    paths = [fetch(root, name, output) for name in FILES]
    output("Unpacking the writer-independent IAM line task")
    return unpack(root, *paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", default=".forma-local/iam")
    try:
        print(prepare(parser.parse_args().folder))
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
