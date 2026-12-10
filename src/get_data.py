"""
Download the three NSL-KDD files into ./data and check they are the genuine files.

    python src/get_data.py
"""
import hashlib
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/9d544d0eb9b87d7e2f43ff65733bdb644631d12f/"
FILES = {
    "KDDTrain+.txt": "1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95",
    "KDDTest+.txt": "fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84",
    "KDDTest-21.txt": "746993ac9e25868827cacf09eab450050a2a1056e1ce48a1ad39f5dc801d531d",
}
DATA = Path(__file__).resolve().parent.parent / "data"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    DATA.mkdir(exist_ok=True)
    for name, digest in FILES.items():
        path = DATA / name
        if path.exists() and sha256(path) == digest:
            print(f"ok      {name}")
            continue
        print(f"get     {name}")
        urllib.request.urlretrieve(BASE + name.replace("+", "%2B"), path)
        if sha256(path) != digest:
            raise SystemExit(f"{name}: checksum does not match the original NSL-KDD file")
        print(f"ok      {name}")


if __name__ == "__main__":
    main()
