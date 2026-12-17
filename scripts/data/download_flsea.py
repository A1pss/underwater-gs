"""按序列从 Kaggle 下载 FLSea-VI 的部分文件（Kaggle 网页只能整包下 92 GB）。

用法（需要 Kaggle 账号的 API token，放在 ~/.kaggle/kaggle.json，见 https://www.kaggle.com/settings ）：
    python scripts/data/download_flsea.py --out $UWGS_DATA/raw/flsea_vi \
        --seqs red_sea/coral_table_loop red_sea/sub_pier canyons/tiny_canyon --parts imgs depth
只下指定序列的指定子目录，以及每个序列根目录下的小文件和 calibration 目录里的标定文本。已存在且大小一致的文件跳过，可断点续跑。
"""
import argparse
import json
import os
import sys
import urllib.parse

import requests

DATASET = "viseaonlab/flsea-vi"
API = "https://www.kaggle.com/api/v1"


def auth():
    p = os.path.expanduser("~/.kaggle/kaggle.json")
    if not os.path.exists(p):
        sys.exit(f"缺少 {p}：在 Kaggle 网站 Settings -> API -> Create New Token 下载后放到这里")
    c = json.load(open(p))
    return (c["username"], c["key"])


def list_files(s):
    files, tok = [], None
    while True:
        url = f"{API}/datasets/list/{DATASET}?pageSize=1000"
        if tok:
            url += "&pageToken=" + urllib.parse.quote(tok)
        d = s.get(url, timeout=60).json()
        files += d.get("datasetFiles", [])
        tok = d.get("nextPageTokenNullable")
        if not tok:
            return [(f["name"], f["totalBytes"]) for f in files]


def wanted(name, seqs, parts):
    p = name.split("/")
    if len(p) >= 3 and p[1] == "calibration":
        return len(p) == 3  # 只要 calibration 目录下的文本，不要标定板图像
    for q in seqs:
        if name.startswith(q + "/"):
            rest = name[len(q) + 1:].split("/")
            return len(rest) == 1 or rest[0] in parts
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--parts", nargs="+", default=["imgs", "depth"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    s = requests.Session()
    s.auth = auth()
    todo = [(n, b) for n, b in list_files(s) if wanted(n, a.seqs, a.parts)]
    print(f"共 {len(todo)} 个文件，{sum(b for _, b in todo) / 1e9:.2f} GB")
    if a.dry_run:
        return
    for i, (n, b) in enumerate(todo):
        dst = os.path.join(a.out, n)
        if os.path.exists(dst) and os.path.getsize(dst) == b:
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        url = f"{API}/datasets/download/{DATASET}/{urllib.parse.quote(n)}"
        r = s.get(url, timeout=120, stream=True)
        r.raise_for_status()
        with open(dst + ".part", "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        os.replace(dst + ".part", dst)
        if i % 200 == 0:
            print(f"{i}/{len(todo)} {n}")
    print("完成")


if __name__ == "__main__":
    main()
