"""Importação opcional dos originais CC0. O jogo só lê os atlas locais."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
from urllib.parse import urlsplit
import zipfile

MANIFEST = Path(__file__).with_name("surfaces.sha256")


def fetch(url):
    return subprocess.check_output([
        "curl", "-fsSL", "--proto", "=https", "--retry", "2", "--max-time", "90",
        "-A", "Cosmos Engine material import", url,
    ])


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    metadata = {}
    for line in MANIFEST.read_text().splitlines():
        # As fotos que enchem a tela vêm em 4K; o importador as reduz.
        digest, name, *size = line.split()
        path = out / name
        asset, channel = name[:-4].rsplit("_", 1)
        if channel == "gl":
            asset, channel = asset[:-4], "nor_gl"
        if path.exists():
            data = path.read_bytes()
        elif name.endswith(".zip"):
            data = fetch("https://ambientcg.com/get?file=" + name)
        else:
            if asset not in metadata:
                metadata[asset] = json.loads(fetch("https://api.polyhaven.com/files/" + asset))
            record = metadata[asset][channel]
            if channel != "tonemapped":
                record = record[size[0] if size else "1k"]["jpg"]
            url = record["url"]
            host = urlsplit(url).hostname or ""
            if not (host.endswith(".polyhaven.com") or host.endswith(".polyhaven.org")):
                raise ValueError(url)
            data = fetch(url)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Origem alterada, verificar {name}")
        if not path.exists():
            path.write_bytes(data)
        if name.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as pack:
                for item in pack.namelist():
                    if item.endswith(".jpg") and "/" not in item:
                        (out / item).write_bytes(pack.read(item))
        print(name, "OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pasta", type=Path)
    main(parser.parse_args().pasta)
