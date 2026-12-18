"""按序列从 Kaggle 下载 FLSea-VI 的部分文件（Kaggle 网页只能整包下 92 GB）。

用法（需要 Kaggle API token：新版是一串 token，存进 ~/.kaggle/access_token；旧版 kaggle.json 也支持，见 https://www.kaggle.com/settings ）：
    python scripts/data/download_flsea.py --out $UWGS_DATA/raw/flsea_vi \
        --seqs red_sea/coral_table_loop red_sea/sub_pier canyons/tiny_canyon --parts imgs depth
只下指定序列的指定子目录，以及每个序列根目录下的小文件和 calibration 目录里的标定文本。已存在且大小一致的文件跳过，可断点续跑。
"""
import argparse
import json
import os
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import requests

DATASET = "viseaonlab/flsea-vi"
API = "https://www.kaggle.com/api/v1"


def make_session():
    s = requests.Session()
    tok = os.path.expanduser("~/.kaggle/access_token")
    js = os.path.expanduser("~/.kaggle/kaggle.json")
    if os.environ.get("KAGGLE_API_TOKEN"):
        s.headers["Authorization"] = "Bearer " + os.environ["KAGGLE_API_TOKEN"].strip()
    elif os.path.exists(tok):
        s.headers["Authorization"] = "Bearer " + open(tok).read().strip()
    elif os.path.exists(js):
        c = json.load(open(js))
        s.auth = (c["username"], c["key"])
    else:
        sys.exit("缺少 Kaggle token：在 Kaggle 网站 Settings -> API 生成后存到 ~/.kaggle/access_token")
    return s


def list_files(s, cache):
    """列出数据集全部文件（约 6.8 万个，分页 200 个一页），结果缓存到 cache，避免重复请求。"""
    if os.path.exists(cache):
        return [tuple(x) for x in json.load(open(cache))]
    files, tok = [], None
    while True:
        url = f"{API}/datasets/list/{DATASET}?pageSize=1000"
        if tok:
            url += "&pageToken=" + urllib.parse.quote(tok)
        for attempt in range(10):
            try:
                r = s.get(url, timeout=60)
            except requests.RequestException:
                time.sleep(10 * (attempt + 1))
                continue
            d = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            if r.status_code == 200 and not d.get("errorMessage") and "datasetFiles" in d:
                break
            time.sleep(10 * (attempt + 1))  # 限流时退避
        else:
            sys.exit("列文件失败，稍后重跑")
        files += d["datasetFiles"]
        tok = d.get("nextPageTokenNullable")
        if not tok:
            break
    # 不同认证方式下字段名不同（name / nameNullable）
    out = [(f.get("name") or f.get("nameNullable"), f.get("totalBytes") or f.get("totalBytesNullable") or 0) for f in files]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(out, open(cache, "w"))
    return out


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
    ap.add_argument("--workers", type=int, default=1)  # Kaggle 并发会被 429 限流，串行约 1.7 秒一个文件
    a = ap.parse_args()
    s = make_session()
    allf = list_files(s, os.path.join(a.out, "file_list.json"))
    print(f"数据集共 {len(allf)} 个文件", flush=True)
    todo = [(n, b) for n, b in allf if wanted(n, a.seqs, a.parts)]
    print(f"共 {len(todo)} 个文件，{sum(b for _, b in todo) / 1e9:.2f} GB", flush=True)
    if a.dry_run:
        return

    def get(item):
        n, b = item
        dst = os.path.join(a.out, n)
        if os.path.exists(dst) and os.path.getsize(dst) == b:
            return 0
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        url = f"{API}/datasets/download/{DATASET}/{urllib.parse.quote(n, safe='')}"
        for _ in range(50):
            try:
                r = s.get(url, timeout=120, stream=True)
                if r.status_code == 429:  # 限流：按服务器给的 Retry-After 等待，不计入重试次数
                    time.sleep(int(r.headers.get("Retry-After", "10")) + 1)
                    continue
                r.raise_for_status()
                with open(dst + ".part", "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                if os.path.getsize(dst + ".part") != b:
                    raise IOError(f"大小不符 {n}")
                os.replace(dst + ".part", dst)
                return 1
            except Exception as e:  # 网络抖动或限流（429）时退避重试
                err = e
                time.sleep(min(20 * (_ + 1), 120))
        print("失败", n, err, flush=True)
        return -1

    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(get, todo))
    print(f"新下载 {res.count(1)}，已存在 {res.count(0)}，失败 {res.count(-1)}")
    print("完成")


if __name__ == "__main__":
    main()
