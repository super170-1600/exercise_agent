"""批量下载公开数据源(10K 生成方案步骤 1)。

- chicago 系列:data.cityofchicago.org Socrata API(配置里 upstream_source 带 $limit)
- 每域下载到配置 path 指定的 CSV

用法:
    python tools/download_public_data.py [--limit 200] [--domain chicago]
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import yaml


def download(url: str, dest: Path, retry: int = 3) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retry):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 research"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            dest.write_bytes(data)
            print(f"  ✅ {dest.name}: {len(data)/1024:.0f}KB")
            return True
        except Exception as exc:
            print(f"  ⚠️ 第{attempt+1}次失败: {exc}")
            time.sleep(3)
    print(f"  ❌ {dest.name} 下载失败")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200, help="chicago 每域行数($limit)")
    ap.add_argument("--domain", default="chicago", choices=["chicago", "all"],
                    help="chicago=仅 chicago 系列;all=含 online_retail 等")
    args = ap.parse_args()

    sources = sorted((REPO / "configs/sources/public").glob("chicago_*.yaml"))
    if args.domain == "all":
        sources += [REPO / "configs/sources/public" / "uci_online_retail.yaml"]

    ok, fail = 0, 0
    for yml in sources:
        spec = yaml.safe_load(yml.read_text(encoding="utf-8"))
        ds = spec["datasets"][0]
        url = ds.get("metadata", {}).get("upstream_source", "")
        if not url:
            print(f"  ⏭️ {ds['dataset_id']}: 无 upstream_source")
            continue
        if "socrata" in url or "cityofchicago" in url:
            url = url.split("?")[0] + f"?$limit={args.limit}"
        print(f"下载 {ds['dataset_id']} ...")
        if download(url, REPO / ds["path"]):
            ok += 1
        else:
            fail += 1
        time.sleep(1)
    print(f"\n完成:成功 {ok} / 失败 {fail}")


if __name__ == "__main__":
    main()
