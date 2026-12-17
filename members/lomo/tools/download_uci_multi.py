"""批量下载 UCI 数据集并自动生成源配置(10K 方案:扩大领域范围)。

10 个新域:car_evaluation / iris / wine_classification / energy_efficiency /
forest_fires / wholesale_customers / auto_mpg / seeds / glass / diabetes

流程:
1. 下载 static/public/{id}/{slug}.zip
2. 定位主数据文件(.data/.csv/.txt),统一转 UTF-8 CSV
3. 预置表头(各域属性名),数值/枚举类型自动推断
4. 生成 configs/sources/public/uci_{domain}.yaml(limit 500)
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

DATASETS = {
    "car_evaluation": {
        "id": "19", "slug": "car+evaluation", "member": "car.data",
        "header": ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"],
    },
    "iris": {
        "id": "53", "slug": "iris", "member": "iris.data",
        "header": ["sepal_length", "sepal_width", "petal_length", "petal_width", "class"],
    },
    "wine_classification": {
        "id": "109", "slug": "wine", "member": "wine.data",
        "header": ["alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium",
                   "total_phenols", "flavanoids", "nonflavanoid_phenols", "proanthocyanins",
                   "color_intensity", "hue", "od280_od315", "proline", "class"],
    },
    "energy_efficiency": {
        "id": "242", "slug": "energy+efficiency", "member": "ENB2012_data.xlsx",
        "header": ["relative_compactness", "surface_area", "wall_area", "roof_area",
                   "height", "orientation", "glazing_area", "glazing_area_distribution",
                   "heating_load", "cooling_load"],
    },
    "forest_fires": {
        "id": "162", "slug": "forest+fires", "member": "forestfires.csv",
        "header": ["x_coord", "y_coord", "month", "day", "ffmc", "dmc", "dc", "isi",
                   "temp", "relative_humidity", "wind", "rain", "area"],
    },
    "wholesale_customers": {
        "id": "292", "slug": "wholesale+customers", "member": "Wholesale customers data.csv",
        "header": ["channel", "region", "fresh", "milk", "grocery", "frozen",
                   "detergents_paper", "delicatessen"],
    },
    "auto_mpg": {
        "id": "9", "slug": "auto+mpg", "member": "auto-mpg.data",
        "header": ["mpg", "cylinders", "displacement", "horsepower", "weight",
                   "acceleration", "model_year", "origin", "car_name"],
    },
    "seeds": {
        "id": "236", "slug": "seeds", "member": "seeds_dataset.txt",
        "header": ["area", "perimeter", "compactness", "length_of_kernel",
                   "width_of_kernel", "asymmetry_coefficient", "length_of_kernel_groove", "class"],
    },
    "glass": {
        "id": "42", "slug": "glass+identification", "member": "glass.data",
        "header": ["id", "refractive_index", "sodium", "magnesium", "aluminum",
                   "silicon", "potassium", "calcium", "barium", "iron", "class"],
    },
    "diabetes": {
        "id": "34", "slug": "pima+indians+diabetes", "member": "pima-indians-diabetes.data",
        "header": ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
                   "insulin", "bmi", "diabetes_pedigree", "age", "class"],
    },
}

DOMAIN_CN = {
    "car_evaluation": "car evaluation", "iris": "iris flower measurement",
    "wine_classification": "wine chemical analysis", "energy_efficiency": "building energy efficiency",
    "forest_fires": "forest fire weather", "wholesale_customers": "wholesale customer spending",
    "auto_mpg": "automobile specification", "seeds": "wheat seed measurement",
    "glass": "glass chemical composition", "diabetes": "diabetes diagnostic measurement",
}


def fetch_zip(url: str) -> zipfile.ZipFile:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    data = urllib.request.urlopen(req, timeout=120).read()
    return zipfile.ZipFile(io.BytesIO(data))


def to_csv_rows(name: str, z: zipfile.ZipFile, member: str, header: list[str], max_rows: int):
    if member.endswith(".xlsx"):
        import openpyxl
        wb = openpyxl.load_workbook(io.BytesIO(z.read(member)), read_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        wb.close()
        return header, [r for r in rows[:max_rows] if any(v is not None for v in r)]
    raw = z.read(member).decode("utf-8", errors="replace")
    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    # car.data 等 .data 文件用逗号分隔;auto-mpg 用空白分隔(且 car_name 含空格)
    if name == "auto_mpg":
        parsed = []
        for l in lines:
            parts = l.split()
            if len(parts) >= 8:
                parsed.append(parts[:8] + [" ".join(parts[8:])])
    else:
        parsed = [l.split(",") for l in lines]
    return header, parsed[:max_rows]


def gen_config(domain: str, header: list[str], max_rows: int) -> str:
    numeric = []
    for h in header:
        if h in ("class", "month", "day", "car_name", "origin", "channel", "region", "doors", "persons", "id"):
            continue
        numeric.append(h)
    types = {h: "number" for h in numeric} if numeric else {}
    return f"""datasets:
- dataset_id: uci_{domain}
  domain: {domain}
  language: en
  path: data/raw/public/{domain}_uci_full.csv
  format: csv
  encoding: utf-8
  field_map:
{chr(10).join(f'    {h}: {h}' for h in header)}
  types:
{chr(10).join(f'    {h}: number' for h in numeric)}
  required_fields: []
  limit: {max_rows}
  metadata:
    upstream_source: UCI archive
    domain_cn: {DOMAIN_CN.get(domain, domain)}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="all")
    ap.add_argument("--max_rows", type=int, default=500)
    args = ap.parse_args()

    names = list(DATASETS) if args.domain == "all" else [d.strip() for d in args.domain.split(",")]
    for name in names:
        meta = DATASETS[name]
        url = f"https://archive.ics.uci.edu/static/public/{meta['id']}/{meta['slug']}.zip"
        print(f"[{name}] 下载 {url.split('/')[-1]}")
        try:
            z = fetch_zip(url)
        except Exception as exc:
            print(f"  ❌ {exc}")
            continue
        header, rows = to_csv_rows(name, z, meta["member"], meta["header"], args.max_rows)
        out = REPO / "data/raw/public" / f"{name}_uci_full.csv"
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            for r in rows:
                w.writerow(r)
        cfg = REPO / "configs/sources/public" / f"uci_{name}.yaml"
        cfg.write_text(gen_config(name, header, args.max_rows), encoding="utf-8")
        print(f"  ✅ CSV {len(rows)} 行 → {out.name} | 配置 → {cfg.name}")


if __name__ == "__main__":
    main()
