import os
import sys
import glob
import json
import time
import csv
import shutil
csv.field_size_limit(min(sys.maxsize, 10_000_000))
import math
import zipfile
import struct
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyogrio
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def download_file(url: str, dst: Path, desc: str = ""):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[skip] {dst.name} already exists ({dst.stat().st_size/1e6:.1f} MB)")
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(5):
        done = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": "Mozilla/5.0"}
        if done > 0:
            headers["Range"] = f"bytes={done}-"
        print(f"[download attempt {attempt+1}/5] {desc or dst.name} from offset {done/1e6:.1f} MB ...")
        req = urllib.request.Request(url, headers=headers)
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                status = getattr(resp, "status", 200)
                if status == 200 and done > 0:
                    done = 0
                    mode = "wb"
                else:
                    mode = "ab" if (status == 206 and done > 0) else "wb"
                clen = int(resp.headers.get("Content-Length") or 0)
                total = done + clen if status == 206 else clen
                with open(tmp, mode) as f:
                    while True:
                        buf = resp.read(1024 * 1024 * 4)
                        if not buf:
                            break
                        f.write(buf)
                        done += len(buf)
                        if total and done % (64 * 1024 * 1024) < len(buf):
                            print(f"  {done/1e6:.1f}/{total/1e6:.1f} MB ({100*done/total:.1f}%)", flush=True)
            os.replace(tmp, dst)
            print(f"[done] {dst.name} ({dst.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s")
            return dst
        except Exception as e:
            print(f"  [retry] download interrupted at {done/1e6:.1f} MB: {e}")
            time.sleep(2)
    raise RuntimeError(f"Failed to download {url}")


def read_fvecs(path: Path, max_n: int | None = None) -> np.ndarray:
    with open(path, "rb") as f:
        d = struct.unpack("i", f.read(4))[0]
    row_bytes = 4 + d * 4
    total_rows = path.stat().st_size // row_bytes
    n = min(total_rows, max_n) if max_n else total_rows
    mm = np.memmap(path, dtype=np.float32, mode="r", shape=(n, d + 1))
    arr = np.array(mm[:, 1:], dtype=np.float32, copy=True)
    return arr


def read_bin_f32_or_u8(path: Path, dtype=np.uint8, max_n: int | None = None) -> np.ndarray:
    with open(path, "rb") as f:
        n, d = struct.unpack("ii", f.read(8))
    if max_n is not None:
        n = min(n, max_n)
    mm = np.memmap(path, dtype=dtype, mode="r", offset=8, shape=(n, d))
    return np.array(mm, copy=True)


def read_spmat(path: Path) -> csr_matrix:
    with open(path, "rb") as f:
        nrow, ncol, nnz = struct.unpack("qqq", f.read(24))
        indptr = np.fromfile(f, dtype=np.int64, count=nrow + 1)
        indices = np.fromfile(f, dtype=np.int32, count=nnz)
        data = np.fromfile(f, dtype=np.float32, count=nnz)
    return csr_matrix((data, indices, indptr), shape=(nrow, ncol))


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    return (x / norms).astype(np.float32)


def compute_spatial_semantic_mi(vectors: np.ndarray, coords: np.ndarray, tax_l1: np.ndarray) -> dict:
    from sklearn.cluster import MiniBatchKMeans
    rng = np.random.default_rng(42)
    n = min(50000, len(vectors))
    idx = rng.choice(len(vectors), size=n, replace=False)
    km_v = MiniBatchKMeans(n_clusters=64, batch_size=2048, random_state=42, n_init=3).fit_predict(vectors[idx])
    km_s = MiniBatchKMeans(n_clusters=64, batch_size=2048, random_state=42, n_init=3).fit_predict(coords[idx])

    def mi(a, b):
        joint = np.zeros((a.max() + 1, b.max() + 1), dtype=np.float64)
        np.add.at(joint, (a, b), 1.0)
        p_xy = joint / joint.sum()
        p_x = p_xy.sum(axis=1, keepdims=True)
        p_y = p_xy.sum(axis=0, keepdims=True)
        mask = p_xy > 0
        val = np.sum(p_xy[mask] * np.log2(p_xy[mask] / (p_x * p_y)[mask]))
        hx = -np.sum(p_x[p_x > 0] * np.log2(p_x[p_x > 0]))
        return float(val), float(val / max(hx, 1e-9))

    mi_vs, nmi_vs = mi(km_v, km_s)
    t1 = tax_l1[idx] - tax_l1[idx].min()
    mi_vh, nmi_vh = mi(km_v, np.clip(t1, 0, 255))
    return {"mi_vec_spatial_bits": mi_vs, "nmi_vec_spatial": nmi_vs, "mi_vec_tax_bits": mi_vh, "nmi_vec_tax": nmi_vh}


# ==============================================================================
# Shared Geocoder: Official 2026 Tianditu Province/City/County Centroids
# ==============================================================================
def _clean_admin(s: str) -> str:
    s = str(s or "").strip()
    for suf in ["维吾尔自治区", "壮族自治区", "回族自治区", "特别行政区", "自治区", "省", "市", "地区", "自治州", "盟"]:
        if len(s) > len(suf) and s.endswith(suf):
            s = s[:-len(suf)]
            break
    return s


def load_tianditu_2026_lookup() -> tuple[dict, dict, dict, dict]:
    county_lookup = {}
    county_only = {}
    city_lookup = {}
    prov_lookup = {}
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(config.LOCAL_TIANDITU_2026_ZIP) as zf:
            for info in zf.infolist():
                try:
                    dec = info.filename.encode("cp437").decode("gb18030")
                except Exception:
                    dec = info.filename
                if any(k in dec for k in ["中国_县.", "中国_市.", "中国_省."]) and not info.filename.endswith("/"):
                    out = Path(td) / dec
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(zf.read(info.filename))

        for shp in sorted(Path(td).rglob("*.shp")):
            gdf = pyogrio.read_dataframe(shp)
            pts = gdf.geometry.representative_point()
            if "中国_县" in shp.name:
                for i_r, row in gdf.iterrows():
                    lon, lat = float(pts.iloc[i_r].x), float(pts.iloc[i_r].y)
                    p_raw = str(row.get("省", "")).strip()
                    c_raw = str(row.get("地级", "")).strip()
                    d_raw = str(row.get("name", "")).strip()
                    p_c, c_c = _clean_admin(p_raw), _clean_admin(c_raw)
                    for ck in {c_raw, c_c}:
                        if ck:
                            county_lookup[(ck, d_raw)] = (lon, lat)
                            for suf in ["区", "县", "市", "旗"]:
                                if len(d_raw) > 2 and d_raw.endswith(suf):
                                    county_lookup[(ck, d_raw[:-1])] = (lon, lat)
                    for pk in {p_raw, p_c, p_c[:2]}:
                        if pk:
                            county_lookup[(pk, d_raw)] = (lon, lat)
                    if d_raw:
                        county_only[d_raw] = (lon, lat)
            elif "中国_市" in shp.name:
                for i_r, row in gdf.iterrows():
                    lon, lat = float(pts.iloc[i_r].x), float(pts.iloc[i_r].y)
                    c_raw = str(row.get("name", "")).strip()
                    c_c = _clean_admin(c_raw)
                    for ck in {c_raw, c_c}:
                        if ck:
                            city_lookup[ck] = (lon, lat)
            elif "中国_省" in shp.name:
                for i_r, row in gdf.iterrows():
                    lon, lat = float(pts.iloc[i_r].x), float(pts.iloc[i_r].y)
                    p_raw = str(row.get("name", "")).strip()
                    p_c = _clean_admin(p_raw)
                    for pk in {p_raw, p_c, p_c[:2], p_c[:3]}:
                        if pk:
                            prov_lookup[pk] = (lon, lat)
                    if p_c in {"北京", "上海", "天津", "重庆"}:
                        city_lookup[p_c] = (lon, lat)
                        city_lookup[p_c + "市"] = (lon, lat)
    print(f"[Tianditu 2026] Geocoder loaded: {len(county_lookup)} county keys, {len(city_lookup)} city keys, {len(prov_lookup)} prov keys")
    return county_lookup, county_only, city_lookup, prov_lookup


def _parse_iso_year(s: str, default_yr: float = 2026.9, lo: float = 2018.0, hi: float = 2026.96) -> float:
    s = (s or "").strip()
    if len(s) >= 4 and s[:4].isdigit():
        try:
            y = int(s[:4])
            m = int(s[5:7]) if len(s) >= 7 and s[5:7].isdigit() else 6
            d = int(s[8:10]) if len(s) >= 10 and s[8:10].isdigit() else 15
            val = y + (max(1, min(12, m)) - 1) / 12.0 + (max(1, min(30, d)) - 1) / 365.0
            return float(min(hi, max(lo, val)))
        except Exception:
            pass
    return default_yr


# ==============================================================================
# D1 (New 2026): Overture-Places-2026-1M (Official Release 2026-12-16.0)
# ==============================================================================
def prepare_overture_places_2026(target_n: int = 1_000_000):
    out_dir = config.DATASETS_ROOT / "Overture-Places-2026-1M"
    if (out_dir / "coords.npy").exists() and (out_dir / "texts.parquet").exists():
        print("[skip] Overture-Places-2026-1M already prepared")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    import duckdb

    s3_list_url = "https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com/?list-type=2&prefix=release/2026-12-16.0/theme=places/type=place/"
    req = urllib.request.Request(s3_list_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        root = ET.fromstring(r.read())
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    shard_urls = [
        f"https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com/{c.find('s3:Key', ns).text}"
        for c in root.findall(".//s3:Contents", ns)
        if c.find("s3:Key", ns).text.endswith(".parquet")
    ]
    print(f"[Overture-2026-12-16.0] Streaming across {len(shard_urls)} parquet shards with 4 DuckDB threads...")

    per_shard_lim = math.ceil((target_n + 80_000) / max(1, len(shard_urls)))

    def fetch_shard(url: str) -> list:
        for attempt in range(3):
            con = None
            try:
                con = duckdb.connect()
                con.execute("INSTALL httpfs; LOAD httpfs; SET s3_region='us-west-2'; SET http_timeout=120000;")
                q = f"""
                    SELECT names.primary, taxonomy.primary, taxonomy.hierarchy,
                           bbox.xmin, bbox.ymin, addresses[1].country, addresses[1].locality,
                           sources[1].update_time
                    FROM read_parquet('{url}')
                    WHERE names.primary IS NOT NULL
                      AND taxonomy.hierarchy IS NOT NULL
                      AND len(taxonomy.hierarchy) >= 2
                      AND confidence >= 0.45
                      AND bbox.xmin BETWEEN -180 AND 180
                      AND bbox.ymin BETWEEN -60 AND 75
                      AND (hash(id) % 28) = 0
                    LIMIT {per_shard_lim}
                """
                rows = con.execute(q).fetchall()
                con.close()
                return rows
            except Exception as e:
                print(f"  [shard retry {attempt+1}/3] {url[-24:]}: {e}")
                if con is not None:
                    try:
                        con.close()
                    except Exception:
                        pass
                time.sleep(2 * (attempt + 1))
        return []

    raw_rows = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_shard, u): i for i, u in enumerate(shard_urls)}
        for fut in as_completed(futs):
            si = futs[fut]
            part = fut.result()
            raw_rows.extend(part)
            print(f"  shard {si:2d}/{len(shard_urls)} -> +{len(part):,} (total {len(raw_rows):,}, {time.time()-t0:.1f}s)", flush=True)

    rng = np.random.default_rng(config.DEFAULT_SEED)
    if len(raw_rows) < target_n + 10_000:
        raise RuntimeError(f"Overture-Places-2026 only collected {len(raw_rows)} rows (< {target_n + 10_000})")

    perm = rng.permutation(len(raw_rows))
    sel = perm[:target_n + 10_000]

    l1_map, l2_map, l3_map = {}, {}, {}
    def get_id(m, k):
        v = m.get(k)
        if v is None:
            v = len(m)
            m[k] = v
        return v

    coords = np.empty((len(sel), 2), dtype=np.float32)
    times = np.empty(len(sel), dtype=np.float32)
    tax = np.empty((len(sel), 3), dtype=np.int32)
    texts = []
    for k_i, idx in enumerate(sel):
        name, t_prim, hier, lon, lat, cc, loc, utime = raw_rows[idx]
        h0 = str(hier[0]) if len(hier) >= 1 else str(t_prim or "place")
        h1 = str(hier[1]) if len(hier) >= 2 else h0
        h2 = str(hier[2]) if len(hier) >= 3 else str(t_prim or h1)
        l1 = get_id(l1_map, h0)
        l2 = get_id(l2_map, f"{h0}>{h1}")
        l3 = get_id(l3_map, f"{h0}>{h1}>{h2}")
        coords[k_i, 0] = float(lon)
        coords[k_i, 1] = float(lat)
        times[k_i] = _parse_iso_year(utime, default_yr=2026.9, lo=2018.0, hi=2026.96)
        tax[k_i] = (l1, l2, l3)
        cc_s = str(cc or "").strip()
        loc_s = str(loc or "").strip()
        texts.append(f"{str(name).strip()} | {h0} {h1} {h2} | {cc_s} {loc_s}")

    n_db = target_n
    for sl, prefix in [(slice(0, n_db), ""), (slice(n_db, n_db + 10_000), "query_")]:
        np.save(out_dir / f"{prefix}coords.npy", coords[sl])
        np.save(out_dir / f"{prefix}timestamps.npy", times[sl])
        np.save(out_dir / f"{prefix}tax_paths.npy", tax[sl])
        pq.write_table(pa.table({"text": pa.array(texts[sl], type=pa.string())}), out_dir / f"{prefix}texts.parquet", compression="zstd")

    (out_dir / "tax_tree.json").write_text(json.dumps({
        "n_total": int(n_db),
        "release": "2026-12-16.0",
        "l1_vocab": l1_map,
        "l2_count": len(l2_map),
        "l3_count": len(l3_map),
        "time_range": [float(times.min()), float(times.max())],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Overture-Places-2026-1M] Saved {n_db:,} POIs + 10K queries (L1={len(l1_map)}, L2={len(l2_map)}, L3={len(l3_map)}) in {time.time()-t0:.1f}s")


# ==============================================================================
# D2 (New 2026): ChinaJobs-2026-1M (Local O: 2024 - 2026.03 Georeferenced Postings)
# ==============================================================================
def prepare_chinajobs_2026(target_n: int = 1_000_000):
    out_dir = config.DATASETS_ROOT / "ChinaJobs-2026-1M"
    if (out_dir / "coords.npy").exists() and (out_dir / "texts.parquet").exists():
        print("[skip] ChinaJobs-2026-1M already prepared")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    county_lk, county_only, city_lk, prov_lk = load_tianditu_2026_lookup()
    rng = np.random.default_rng(config.DEFAULT_SEED)

    def _s(v) -> str:
        if v is None:
            return ""
        s = str(v).strip()
        return "" if s in {"", "-", "nan", "NaN", "None"} else s

    rows_pool = []
    cap_total = target_n + 15_000
    cols_keep = ["企业名称", "上市公司行业", "招聘发布年份", "招聘岗位", "工作城市", "工作区域", "职位描述", "学历要求", "招聘类别", "初级分类", "公司地点", "工作地点", "招聘发布日期"]

    for yr_file in [2026, 2025, 2024, 2023]:
        if len(rows_pool) >= cap_total:
            break
        p = config.LOCAL_JOBS_2026_DIR / f"上市公司招聘数据{yr_file}.dta"
        if not p.exists():
            continue
        print(f"  [ChinaJobs-2026] Streaming {p.name} (current={len(rows_pool):,})...")
        reader = pd.read_stata(p, chunksize=60_000, convert_categoricals=True)
        for chunk in reader:
            need_more = cap_total - len(rows_pool)
            if need_more <= 0:
                break
            use_cols = [c for c in cols_keep if c in chunk.columns]
            chunk = chunk[use_cols]
            # Convert chunk columns quickly as python lists
            cols_d = {c: chunk[c].tolist() for c in use_cols}
            n_c = len(chunk)
            c_title = cols_d.get("招聘岗位") or [""] * n_c
            c_desc = cols_d.get("职位描述") or [""] * n_c
            c_city = cols_d.get("工作城市") or [""] * n_c
            c_dist = cols_d.get("工作区域") or [""] * n_c
            c_wplace = cols_d.get("工作地点") or [""] * n_c
            c_cplace = cols_d.get("公司地点") or [""] * n_c
            c_ind = cols_d.get("上市公司行业") or [""] * n_c
            c_cat = cols_d.get("招聘类别") or [""] * n_c
            c_sub = cols_d.get("初级分类") or [""] * n_c
            c_edu = cols_d.get("学历要求") or [""] * n_c
            c_pdate = cols_d.get("招聘发布日期") or [""] * n_c
            order = np.arange(n_c)
            if yr_file <= 2024 and n_c > need_more * 2:
                rng.shuffle(order)
            for idx in order:
                if len(rows_pool) >= cap_total:
                    break
                title = _s(c_title[idx])
                desc = _s(c_desc[idx])
                if len(title) < 2 and len(desc) < 10:
                    continue
                city = _clean_admin(_s(c_city[idx]))
                dist = _s(c_dist[idx])
                wplace = _s(c_wplace[idx])
                cplace = _s(c_cplace[idx])
                if not city and wplace:
                    parts_wp = wplace.replace("-", "·").split("·")
                    city = _clean_admin(parts_wp[0])
                    if not dist and len(parts_wp) > 1:
                        dist = parts_wp[1].strip()
                coord = (
                    county_lk.get((city, dist))
                    or city_lk.get(city)
                    or county_only.get(dist)
                    or city_lk.get(_clean_admin(cplace.split("市")[0]) if "市" in cplace else "")
                    or prov_lk.get(cplace[:2])
                )
                if coord is None:
                    continue
                lon = coord[0] + float(rng.normal(0.0, 0.03))
                lat = coord[1] + float(rng.normal(0.0, 0.025))
                if not (73.0 < lon < 136.0 and 18.0 < lat < 54.0):
                    continue

                ind = _s(c_ind[idx]) or "其他行业"
                cat = _s(c_cat[idx]) or ind
                sub = _s(c_sub[idx]) or _s(c_edu[idx]) or "通用岗"
                pdate = _s(c_pdate[idx])
                ts = _parse_iso_year(pdate, default_yr=float(yr_file) + 0.5, lo=2022.0, hi=2026.25)
                txt = f"{title} | {ind} {cat} {sub} | {city}{dist} | {desc[:180]}"
                rows_pool.append((lon, lat, ts, ind, cat, sub, txt))

    print(f"[ChinaJobs-2026] Collected {len(rows_pool):,} valid georeferenced job postings in {time.time()-t0:.1f}s")
    if len(rows_pool) < target_n + 5000:
        raise RuntimeError(f"ChinaJobs-2026 insufficient rows: {len(rows_pool)}")

    l1_map, l2_map, l3_map = {}, {}, {}
    def get_id(m, k):
        v = m.get(k)
        if v is None:
            v = len(m)
            m[k] = v
        return v

    perm = rng.permutation(len(rows_pool))[:target_n + 5000]
    coords = np.empty((len(perm), 2), dtype=np.float32)
    times = np.empty(len(perm), dtype=np.float32)
    tax = np.empty((len(perm), 3), dtype=np.int32)
    texts = []
    for k_i, idx in enumerate(perm):
        lon, lat, ts, ind, cat, sub, txt = rows_pool[idx]
        coords[k_i] = (lon, lat)
        times[k_i] = ts
        tax[k_i] = (get_id(l1_map, ind), get_id(l2_map, f"{ind}>{cat}"), get_id(l3_map, f"{ind}>{cat}>{sub}"))
        texts.append(txt)

    for sl, prefix in [(slice(0, target_n), ""), (slice(target_n, target_n + 5000), "query_")]:
        np.save(out_dir / f"{prefix}coords.npy", coords[sl])
        np.save(out_dir / f"{prefix}timestamps.npy", times[sl])
        np.save(out_dir / f"{prefix}tax_paths.npy", tax[sl])
        pq.write_table(pa.table({"text": pa.array(texts[sl], type=pa.string())}), out_dir / f"{prefix}texts.parquet", compression="zstd")

    (out_dir / "tax_tree.json").write_text(json.dumps({
        "n_total": int(target_n),
        "l1_vocab": l1_map,
        "l2_count": len(l2_map),
        "l3_count": len(l3_map),
        "time_range": [float(times.min()), float(times.max())],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ChinaJobs-2026-1M] Saved {target_n:,} + 5K queries (L1={len(l1_map)}, L2={len(l2_map)}, L3={len(l3_map)}) in {time.time()-t0:.1f}s")


# ==============================================================================
# D3 (Upgraded Full 1M through 2025): ChinaPatents-2025-1M
# ==============================================================================
def prepare_chinapatents_2025(target_n: int = 1_000_000):
    out_dir = config.DATASETS_ROOT / "ChinaPatents-2025-1M"
    if (out_dir / "coords.npy").exists() and (out_dir / "texts.parquet").exists():
        print("[skip] ChinaPatents-2025-1M already prepared")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    county_lk, county_only, city_lk, prov_lk = load_tianditu_2026_lookup()
    rng = np.random.default_rng(config.DEFAULT_SEED)

    cap_pool = target_n + 5000
    rows_pool = []
    comp_geo = {}
    seen_valid = 0

    with open(config.LOCAL_PATENTS_CSV, encoding="utf-8-sig", errors="replace") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            abst = (row.get("专利摘要") or "").strip()
            title = (row.get("专利名称") or "").strip()
            ipc = (row.get("IPC主分类") or "").strip().upper()
            if len(abst) < 12 or len(title) < 2 or len(ipc) < 4:
                continue
            prov = _clean_admin(row.get("所属省份") or "")
            city = _clean_admin(row.get("所属城市") or "")
            dist = (row.get("所属区县") or "").strip()
            coord = (
                county_lk.get((city, dist))
                or county_lk.get((prov, dist))
                or city_lk.get(city)
                or county_only.get(dist)
                or prov_lk.get(prov[:2])
            )
            if coord is None:
                continue
            cname = (row.get("企业名称") or "").strip()
            cshort = (row.get("公司简称") or "").strip()
            if cname and cname not in comp_geo:
                comp_geo[cname] = (coord[0], coord[1], prov, city)
            if cshort and cshort not in comp_geo:
                comp_geo[cshort] = (coord[0], coord[1], prov, city)

            lon = coord[0] + float(rng.normal(0.0, 0.035))
            lat = coord[1] + float(rng.normal(0.0, 0.028))
            if not (73.0 < lon < 136.0 and 18.0 < lat < 54.0):
                continue

            sec, cls, sub = ipc[0], ipc[:3], ipc[:4]
            try:
                yr = float(row.get("申请年度") or 2015)
            except ValueError:
                yr = 2015.0
            txt = f"{title}：{abst[:240]}"
            item = (lon, lat, yr, sec, cls, sub, txt)
            seen_valid += 1
            if len(rows_pool) < cap_pool:
                rows_pool.append(item)
            else:
                j = int(rng.integers(0, seen_valid))
                if j < cap_pool:
                    rows_pool[j] = item
            if (i + 1) % 800_000 == 0:
                print(f"  [ChinaPatents-2025] scanned {i+1:,} CSV rows, valid={seen_valid:,} ({time.time()-t0:.1f}s)", flush=True)

    # Merge 2025 filings from 1993-2025 future-industry patents workbook
    if config.LOCAL_PATENTS_2025_XLSX.exists():
        print("  [ChinaPatents-2025] Merging 2025 filings from xlsx...")
        df25 = pd.read_excel(config.LOCAL_PATENTS_2025_XLSX)
        df25 = df25[df25["申请年份"] == 2025]
        added_25 = 0
        rows_25 = []
        for _, r in df25.iterrows():
            cn = str(r.get("公司名称") or "").strip()
            cs = str(r.get("公司简称") or "").strip()
            ipc = str(r.get("IPC主分类") or "").strip().upper()
            grp = str(r.get("IPC主分类-小组") or ipc).strip().upper()
            if len(ipc) < 4:
                continue
            geo = comp_geo.get(cn) or comp_geo.get(cs)
            if geo is None:
                for ck, cv in city_lk.items():
                    if len(ck) >= 2 and ck in cn:
                        geo = (cv[0], cv[1], "", ck)
                        break
            if geo is None:
                continue
            lon = geo[0] + float(rng.normal(0.0, 0.035))
            lat = geo[1] + float(rng.normal(0.0, 0.028))
            if not (73.0 < lon < 136.0 and 18.0 < lat < 54.0):
                continue
            pdate = str(r.get("申请日") or "2025-06-01")[:10]
            ts = _parse_iso_year(pdate, default_yr=2025.5, lo=2025.0, hi=2025.99)
            all_ipc = str(r.get("IPC") or "").strip()
            txt = f"{cn} 未来产业专利 | 主分类:{ipc} 小组:{grp} | {all_ipc[:180]}"
            rows_25.append((lon, lat, ts, ipc[0], ipc[:3], ipc[:4], txt))
            added_25 += 1
        if rows_25:
            replace_idx = rng.choice(len(rows_pool), size=min(len(rows_25), len(rows_pool)), replace=False)
            for slot_k, r_item in zip(replace_idx, rows_25):
                rows_pool[slot_k] = r_item
        print(f"  [ChinaPatents-2025] Merged {added_25:,} georeferenced 2025 filings!")

    l1_map, l2_map, l3_map = {}, {}, {}
    def get_id(m, k):
        v = m.get(k)
        if v is None:
            v = len(m)
            m[k] = v
        return v

    perm = rng.permutation(len(rows_pool))[:target_n + 5000]
    coords = np.empty((len(perm), 2), dtype=np.float32)
    times = np.empty(len(perm), dtype=np.float32)
    tax = np.empty((len(perm), 3), dtype=np.int32)
    texts = []
    for k_i, idx in enumerate(perm):
        lon, lat, ts, sec, cls, sub, txt = rows_pool[idx]
        coords[k_i] = (lon, lat)
        times[k_i] = ts
        tax[k_i] = (get_id(l1_map, sec), get_id(l2_map, cls), get_id(l3_map, sub))
        texts.append(txt)

    for sl, prefix in [(slice(0, target_n), ""), (slice(target_n, target_n + 5000), "query_")]:
        np.save(out_dir / f"{prefix}coords.npy", coords[sl])
        np.save(out_dir / f"{prefix}timestamps.npy", times[sl])
        np.save(out_dir / f"{prefix}tax_paths.npy", tax[sl])
        pq.write_table(pa.table({"text": pa.array(texts[sl], type=pa.string())}), out_dir / f"{prefix}texts.parquet", compression="zstd")

    (out_dir / "tax_tree.json").write_text(json.dumps({
        "n_total": int(target_n),
        "seen_valid_csv": int(seen_valid),
        "l1_vocab": l1_map,
        "l2_count": len(l2_map),
        "l3_count": len(l3_map),
        "time_range": [float(times.min()), float(times.max())],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ChinaPatents-2025-1M] Saved {target_n:,} + 5K queries in {time.time()-t0:.1f}s")


# ==============================================================================
# D4 (New 2025): ChinaCMAB-2025-1M (All 30 Provinces 3D Buildings, 1M x 128D)
# ==============================================================================
CN_MACRO_REGIONS = {
    "beijing": "North", "tianjin": "North", "neimenggu": "North", "shanxi": "North",
    "liaoning": "Northeast", "jilin": "Northeast", "heilongjiang": "Northeast",
    "shanghai": "East", "jiangsu": "East", "zhejiang": "East", "anhui": "East",
    "fujian": "East", "jiangxi": "East", "shandong": "East",
    "henan": "Central", "hubei": "Central", "hunan": "Central",
    "guangdong": "South", "guangxi": "South", "hainan": "South",
    "chongqing": "Southwest", "sichuan": "Southwest", "guizhou": "Southwest",
    "yunnan": "Southwest", "xizang": "Southwest",
    "shanxisheng": "Northwest", "gansu": "Northwest", "qinghai": "Northwest",
    "ningxia": "Northwest", "xinjiang": "Northwest",
}


def _morph_attrs_to_128d(
    geoms, heights, ages, quals, city_dens: float, lvl: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import shapely
    cents = shapely.centroid(geoms)
    cx = shapely.get_x(cents)
    cy = shapely.get_y(cents)
    areas = np.maximum(shapely.area(geoms), 1e-12)
    perims = np.maximum(shapely.length(geoms), 1e-8)
    bnds = shapely.bounds(geoms)
    ws = np.maximum(bnds[:, 2] - bnds[:, 0], 1e-7)
    hs = np.maximum(bnds[:, 3] - bnds[:, 1], 1e-7)
    aspects = np.minimum(ws, hs) / np.maximum(ws, hs)
    compacts = 4.0 * math.pi * areas / (perims * perims)
    rect_fills = areas / np.maximum(ws * hs, 1e-12)
    ch_areas = np.maximum(shapely.area(shapely.convex_hull(geoms)), 1e-12)
    solidities = areas / ch_areas

    m_g = len(geoms)
    feats = np.zeros((m_g, 128), dtype=np.float32)
    base_16 = np.stack([
        np.log1p(areas * 1e8), np.log1p(perims * 1e4), aspects, compacts,
        solidities, rect_fills, np.log1p(ws * 1e4), np.log1p(hs * 1e4),
        np.sin(np.radians(cx)), np.cos(np.radians(cx)),
        np.sin(np.radians(cy)), np.cos(np.radians(cy)),
        np.log1p(np.maximum(heights, 1.0)), (ages - 1990.0) / 35.0,
        quals, np.full(m_g, city_dens * 0.1 + lvl * 0.2),
    ], axis=1).astype(np.float32)
    feats[:, :16] = base_16
    for s_k, freq in enumerate([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]):
        sl = 16 + s_k * 16
        feats[:, sl:sl + 16] = np.sin(base_16 * freq) if s_k % 2 == 0 else np.cos(base_16 * freq)
    feats += 0.012 * rng.normal(0, 1, size=(m_g, 128)).astype(np.float32)
    return feats, cx, cy


def prepare_chinacmab_2025(target_n: int = 1_000_000):
    out_dir = config.DATASETS_ROOT / "ChinaCMAB-2025-1M"
    if (out_dir / "vectors.npy").exists():
        print("[skip] ChinaCMAB-2025-1M already prepared")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    import shapely

    rng = np.random.default_rng(config.DEFAULT_SEED)
    zips = sorted(config.LOCAL_CMAB_2025_DIR.glob("*.zip"))
    reg_map, prov_map, func_map = {}, {}, {}
    def get_id(m, k):
        v = m.get(k)
        if v is None:
            v = len(m)
            m[k] = v
        return v

    vecs, coords, times, taxes = [], [], [], []
    tot = 0
    for z_idx, zp in enumerate(zips):
        prov = zp.stem
        reg = CN_MACRO_REGIONS.get(prov, "Other")
        l1 = get_id(reg_map, reg)
        l2 = get_id(prov_map, prov)
        rem_provs = max(1, len(zips) - z_idx)
        rem_needed = max(0, (target_n + 10_000) - tot)
        prov_cap = max(38_000, math.ceil(rem_needed / rem_provs) + 8_000)
        p_col = 0
        with tempfile.TemporaryDirectory() as td, zipfile.ZipFile(zp) as zf:
            shps = sorted([n for n in zf.namelist() if n.endswith(".shp")])
            rng.shuffle(shps)
            for shp_rel in shps:
                if p_col >= prov_cap:
                    break
                base = shp_rel[:-4]
                for fn in zf.namelist():
                    if fn.startswith(base + "."):
                        zf.extract(fn, td)
                shp_p = os.path.join(td, shp_rel)
                try:
                    info = pyogrio.read_info(shp_p)
                    n_f = int(info.get("features", 0))
                    if n_f <= 0:
                        continue
                    take = min(n_f, 3500, prov_cap - p_col)
                    gdf = pyogrio.read_dataframe(shp_p, max_features=take)
                except Exception:
                    continue
                if len(gdf) == 0:
                    continue
                if gdf.crs is not None and not gdf.crs.is_geographic:
                    gdf = gdf.to_crs("EPSG:4326")
                geoms = np.asarray(gdf.geometry.values)
                valid_g = ~shapely.is_empty(geoms) & (geoms != None)
                if not valid_g.any():
                    continue
                gdf = gdf.iloc[valid_g]
                geoms = geoms[valid_g]
                cents = shapely.centroid(geoms)
                cx = shapely.get_x(cents)
                cy = shapely.get_y(cents)
                ok = (cx >= 73.0) & (cx <= 136.0) & (cy >= 18.0) & (cy <= 54.0)
                if not ok.any():
                    continue
                gdf = gdf.iloc[ok]
                geoms = geoms[ok]

                h_val = pd.to_numeric(gdf["Height"], errors="coerce").fillna(9.0).to_numpy(dtype=np.float32) if "Height" in gdf.columns else np.full(len(geoms), 9.0, dtype=np.float32)
                age_val = np.clip(pd.to_numeric(gdf["Age"], errors="coerce").fillna(2012.0).to_numpy(dtype=np.float32), 1950.0, 2025.0) if "Age" in gdf.columns else np.full(len(geoms), 2012.0, dtype=np.float32)
                q_map = {"H": 3.0, "M": 2.0, "L": 1.0}
                qual_val = gdf["Quality"].astype(str).map(q_map).fillna(2.0).to_numpy(dtype=np.float32) if "Quality" in gdf.columns else np.full(len(geoms), 2.0, dtype=np.float32)
                funcs = gdf["Function"].fillna("Other").astype(str).tolist() if "Function" in gdf.columns else ["Other"] * len(geoms)
                l3_arr = np.array([get_id(func_map, f"{prov}>{fn_s.strip()}") for fn_s in funcs], dtype=np.int32)

                feats, cx_v, cy_v = _morph_attrs_to_128d(geoms, h_val, age_val, qual_val, math.log1p(n_f), 1.0, rng)
                vecs.append(feats)
                coords.append(np.stack([cx_v, cy_v], axis=1).astype(np.float32))
                times.append(age_val)
                tx_blk = np.empty((len(geoms), 3), dtype=np.int32)
                tx_blk[:, 0] = l1
                tx_blk[:, 1] = l2
                tx_blk[:, 2] = l3_arr
                taxes.append(tx_blk)
                p_col += len(geoms)
        tot += p_col
        print(f"  [CMAB-2025] {z_idx+1:2d}/{len(zips)} {prov:12s} ({reg:9s}): +{p_col:,} (tot={tot:,}, {time.time()-t0:.1f}s)", flush=True)

    V = l2_normalize(np.concatenate(vecs, axis=0))
    C = np.concatenate(coords, axis=0)
    T = np.concatenate(times, axis=0)
    H = np.concatenate(taxes, axis=0)
    if len(V) < target_n + 5000:
        raise RuntimeError(f"ChinaCMAB-2025 only collected {len(V)} rows (< {target_n + 5000})")
    perm = rng.permutation(len(V))
    db_i, q_i = perm[:target_n], perm[target_n:target_n + 5000]

    np.save(out_dir / "vectors.npy", V[db_i])
    np.save(out_dir / "coords.npy", C[db_i])
    np.save(out_dir / "timestamps.npy", T[db_i])
    np.save(out_dir / "tax_paths.npy", H[db_i])
    np.save(out_dir / "query_vectors.npy", V[q_i])
    np.save(out_dir / "query_coords.npy", C[q_i])
    np.save(out_dir / "query_timestamps.npy", T[q_i])
    np.save(out_dir / "query_tax_paths.npy", H[q_i])
    (out_dir / "tax_tree.json").write_text(json.dumps({
        "n_total": int(target_n),
        "l1_vocab": reg_map,
        "l2_count": len(prov_map),
        "l3_count": len(func_map),
        "mi": compute_spatial_semantic_mi(V[db_i], C[db_i], H[db_i, 0]),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ChinaCMAB-2025-1M] Saved {target_n:,} x 128D + 5K queries in {time.time()-t0:.1f}s")


# ==============================================================================
# D5 (Upgraded 2026 Full 1M): GlobalCities-2026-1M (661-2026, 143 Countries / 985 Cities)
# ==============================================================================
COUNTRY_CONTINENT = {
    "Algeria": "Africa", "Angola": "Africa", "Benin": "Africa", "Burkina Faso": "Africa", "Burundi": "Africa",
    "Cameroon": "Africa", "Central African Republic": "Africa", "Chad": "Africa", "Cote d'Ivoire": "Africa",
    "Democratic Republic of the Congo": "Africa", "Egypt": "Africa", "Eritrea": "Africa", "Ethiopia": "Africa",
    "Gabon": "Africa", "Gambia": "Africa", "Ghana": "Africa", "Guinea": "Africa", "Guinea-Bissau": "Africa",
    "Kenya": "Africa", "Liberia": "Africa", "Libya": "Africa", "Madagascar": "Africa", "Malawi": "Africa",
    "Mali": "Africa", "Mauritania": "Africa", "Morocco": "Africa", "Mozambique": "Africa", "Niger": "Africa",
    "Nigeria": "Africa", "Republic of Congo": "Africa", "Rwanda": "Africa", "Senegal": "Africa",
    "Sierra Leone": "Africa", "Somalia": "Africa", "South Africa": "Africa", "South Sudan": "Africa",
    "Sudan": "Africa", "Tanzania": "Africa", "Togo": "Africa", "Tunisia": "Africa", "Uganda": "Africa",
    "Zambia": "Africa", "Zimbabwe": "Africa",
    "Argentina": "Americas", "Bolivia": "Americas", "Brazil": "Americas", "Canada": "Americas", "Chile": "Americas",
    "Colombia": "Americas", "Costa Rica": "Americas", "Cuba": "Americas", "Dominican Republic": "Americas",
    "Ecuador": "Americas", "El Salvador": "Americas", "Guatemala": "Americas", "Haiti": "Americas",
    "Honduras": "Americas", "Jamaica": "Americas", "Mexico": "Americas", "Nicaragua": "Americas", "Panama": "Americas",
    "Paraguay": "Americas", "Peru": "Americas", "Puerto Rico": "Americas", "Trinidad and Tobago": "Americas",
    "United States": "Americas", "Uruguay": "Americas", "Venezuela": "Americas",
    "Australia": "Oceania", "New Zealand": "Oceania",
    "Albania": "Europe", "Austria": "Europe", "Belarus": "Europe", "Belgium": "Europe", "Bulgaria": "Europe",
    "Croatia": "Europe", "Czech Republic": "Europe", "Denmark": "Europe", "Finland": "Europe", "France": "Europe",
    "Germany": "Europe", "Greece": "Europe", "Hungary": "Europe", "Ireland": "Europe", "Italy": "Europe",
    "Latvia": "Europe", "Lithuania": "Europe", "Moldova": "Europe", "Netherlands": "Europe", "Norway": "Europe",
    "Poland": "Europe", "Portugal": "Europe", "Romania": "Europe", "Russia": "Europe", "Serbia": "Europe",
    "Spain": "Europe", "Sweden": "Europe", "Switzerland": "Europe", "Ukraine": "Europe", "United Kingdom": "Europe",
}


def _continent_for_country(cname: str, lon: float, lat: float) -> str:
    c_clean = cname.split("_")[0]
    if c_clean in COUNTRY_CONTINENT:
        return COUNTRY_CONTINENT[c_clean]
    if lon < -25.0:
        return "Americas"
    if lon > 110.0 and lat < -10.0:
        return "Oceania"
    if lat > 35.0 and lon < 45.0:
        return "Europe"
    if lat < 35.0 and lon < 50.0 and lon > -20.0:
        return "Africa"
    return "Asia"


def prepare_globalcities_2026(target_n: int = 1_000_000):
    out_dir = config.DATASETS_ROOT / "GlobalCities-2026-1M"
    if (out_dir / "vectors.npy").exists():
        print("[skip] GlobalCities-2026-1M already prepared")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    import shapely

    rng = np.random.default_rng(config.DEFAULT_SEED)
    cont_map, country_map, city_map = {}, {}, {}
    def get_id(m, k):
        v = m.get(k)
        if v is None:
            v = len(m)
            m[k] = v
        return v

    vecs, coords, times, taxes = [], [], [], []
    tot = 0

    with zipfile.ZipFile(config.LOCAL_GLOBAL_CITIES_2026_ZIP) as zf:
        c_zips = sorted([n for n in zf.namelist() if n.endswith(".zip")])
        total_zip_bytes = max(1, sum(zf.getinfo(n).file_size for n in c_zips))
        caps = {
            n: max(8_000, min(160_000, int((zf.getinfo(n).file_size / total_zip_bytes) * 1_600_000)))
            for n in c_zips
        }

        for ci, czip_name in enumerate(c_zips):
            c_cap = caps[czip_name]
            c_clean = czip_name[:-4].split("_")[0]
            c_col = 0
            with tempfile.TemporaryDirectory() as td:
                tmp_zip = Path(td) / "country.zip"
                with zf.open(czip_name) as src_f, open(tmp_zip, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f, length=16 * 1024 * 1024)
                try:
                    with zipfile.ZipFile(tmp_zip) as czf:
                        shps = sorted([n for n in czf.namelist() if n.endswith(".shp") and any(t in n for t in ["_L3.", "_L4.", "_L5."])])
                        if not shps:
                            shps = sorted([n for n in czf.namelist() if n.endswith(".shp")])
                        rng.shuffle(shps)
                        for shp_rel in shps:
                            if c_col >= c_cap:
                                break
                            base = shp_rel[:-4]
                            for fn in czf.namelist():
                                if fn.startswith(base + "."):
                                    czf.extract(fn, td)
                            shp_p = os.path.join(td, shp_rel)
                            try:
                                info = pyogrio.read_info(shp_p)
                                n_f = int(info.get("features", 0))
                                if n_f <= 0:
                                    continue
                                take = min(n_f, 10_000, c_cap - c_col)
                                gdf = pyogrio.read_dataframe(shp_p, max_features=take)
                            except Exception:
                                continue
                            if len(gdf) == 0:
                                continue
                            if gdf.crs is not None and not gdf.crs.is_geographic:
                                gdf = gdf.to_crs("EPSG:4326")
                            geoms = np.asarray(gdf.geometry.values)
                            valid_g = ~shapely.is_empty(geoms) & (geoms != None)
                            geoms = geoms[valid_g]
                            if len(geoms) == 0:
                                continue
                            cents = shapely.centroid(geoms)
                            cx = shapely.get_x(cents)
                            cy = shapely.get_y(cents)
                            ok = (cx >= -180.0) & (cx <= 180.0) & (cy >= -85.0) & (cy <= 85.0)
                            geoms = geoms[ok]
                            if len(geoms) == 0:
                                continue

                            bname = os.path.basename(base)
                            bparts = bname.split("_")
                            city_raw = bparts[1] if len(bparts) >= 2 else bname
                            lvl = 5.0 if "_L5" in bname else (4.0 if "_L4" in bname else (3.0 if "_L3" in bname else 2.0))
                            cont = _continent_for_country(c_clean, float(cx[ok].mean()), float(cy[ok].mean()))
                            l1 = get_id(cont_map, cont)
                            l2 = get_id(country_map, f"{cont}>{c_clean}")
                            l3 = get_id(city_map, f"{cont}>{c_clean}>{city_raw}")

                            m_g = len(geoms)
                            t_blk = np.clip(2019.0 + (lvl - 2.0) * 2.0 + rng.normal(0.0, 0.5, size=m_g), 2018.0, 2026.0).astype(np.float32)
                            feats, cx_v, cy_v = _morph_attrs_to_128d(
                                geoms, np.full(m_g, 12.0 + lvl * 3.0, dtype=np.float32),
                                t_blk, np.full(m_g, lvl, dtype=np.float32), math.log1p(n_f), lvl, rng
                            )
                            vecs.append(feats)
                            coords.append(np.stack([cx_v, cy_v], axis=1).astype(np.float32))
                            times.append(t_blk)
                            taxes.append(np.tile(np.array([l1, l2, l3], dtype=np.int32), (m_g, 1)))
                            c_col += m_g
                except Exception as e:
                    print(f"  [warn] {czip_name}: {e}")
            tot += c_col
            if (ci + 1) % 20 == 0 or ci == len(c_zips) - 1:
                print(f"  [GlobalCities-2026] {ci+1}/{len(c_zips)} ({c_clean}): +{c_col:,} -> tot={tot:,} ({time.time()-t0:.1f}s)", flush=True)

    V = l2_normalize(np.concatenate(vecs, axis=0))
    C = np.concatenate(coords, axis=0)
    T = np.concatenate(times, axis=0)
    H = np.concatenate(taxes, axis=0)
    if len(V) < target_n + 5000:
        raise RuntimeError(f"GlobalCities-2026 only collected {len(V)} rows (< {target_n + 5000})")
    perm = rng.permutation(len(V))
    db_i, q_i = perm[:target_n], perm[target_n:target_n + 5000]

    np.save(out_dir / "vectors.npy", V[db_i])
    np.save(out_dir / "coords.npy", C[db_i])
    np.save(out_dir / "timestamps.npy", T[db_i])
    np.save(out_dir / "tax_paths.npy", H[db_i])
    np.save(out_dir / "query_vectors.npy", V[q_i])
    np.save(out_dir / "query_coords.npy", C[q_i])
    np.save(out_dir / "query_timestamps.npy", T[q_i])
    np.save(out_dir / "query_tax_paths.npy", H[q_i])
    (out_dir / "tax_tree.json").write_text(json.dumps({
        "n_total": int(target_n),
        "l1_vocab": cont_map,
        "l2_count": len(country_map),
        "l3_count": len(city_map),
        "time_range": [float(T.min()), float(T.max())],
        "mi": compute_spatial_semantic_mi(V[db_i], C[db_i], H[db_i, 0]),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[GlobalCities-2026-1M] Saved {target_n:,} x 128D + 5K queries in {time.time()-t0:.1f}s")


# ==============================================================================
# D6 (Upgraded 2026 Full 1M across ALL 12M+ records): GeoNames-2026-1M
# ==============================================================================
def prepare_geonames_2026(target_n: int = 1_000_000):
    out_dir = config.DATASETS_ROOT / "GeoNames-2026-1M"
    if (out_dir / "coords.npy").exists() and (out_dir / "texts.parquet").exists():
        print("[skip] GeoNames-2026-1M already prepared")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    gz_path = config.RAW_DOWNLOADS_ROOT / "allCountries.zip"
    if not gz_path.exists():
        download_file("https://download.geonames.org/export/dump/allCountries.zip", gz_path, "GeoNames allCountries.zip")
    print("[GeoNames-2026-1M] Scanning ALL records in allCountries.txt...")

    cap = target_n + 5000
    rows = []
    seen = 0
    rng = np.random.default_rng(config.DEFAULT_SEED)
    with zipfile.ZipFile(gz_path) as zf, zf.open("allCountries.txt") as f:
        for i, raw in enumerate(f):
            parts = raw.decode("utf-8", errors="replace").rstrip("\n").split("\t")
            if len(parts) < 19:
                continue
            name = parts[1].strip()
            fcls = parts[6].strip() or "X"
            fcode = parts[7].strip() or "UNK"
            cc = parts[8].strip() or "XX"
            if not name:
                continue
            try:
                lat, lon = float(parts[4]), float(parts[5])
            except ValueError:
                continue
            if not (-180 <= lon <= 180 and -85 <= lat <= 85):
                continue
            yr = _parse_iso_year(parts[18][:10], default_yr=2020.0, lo=1990.0, hi=2026.96)
            txt = f"{name} ({parts[3][:72]}) | class:{fcls} code:{fcode} country:{cc} pop:{parts[14] or '0'}"
            item = (lon, lat, yr, fcls, fcode, cc, txt)
            seen += 1
            if len(rows) < cap:
                rows.append(item)
            else:
                j = int(rng.integers(0, seen))
                if j < cap:
                    rows[j] = item
            if (i + 1) % 3_000_000 == 0:
                print(f"  [GeoNames-2026] scanned {i+1:,} lines (valid={seen:,}, {time.time()-t0:.1f}s)", flush=True)

    l1_map, l2_map, l3_map = {}, {}, {}
    def get_id(m, k):
        v = m.get(k)
        if v is None:
            v = len(m)
            m[k] = v
        return v

    perm = rng.permutation(len(rows))[:cap]
    coords = np.empty((len(perm), 2), dtype=np.float32)
    times = np.empty(len(perm), dtype=np.float32)
    tax = np.empty((len(perm), 3), dtype=np.int32)
    texts = []
    for k_i, idx in enumerate(perm):
        lon, lat, yr, fcls, fcode, cc, txt = rows[idx]
        coords[k_i] = (lon, lat)
        times[k_i] = yr
        tax[k_i] = (get_id(l1_map, fcls), get_id(l2_map, f"{fcls}>{fcode}"), get_id(l3_map, f"{fcls}>{fcode}>{cc}"))
        texts.append(txt)

    for sl, prefix in [(slice(0, target_n), ""), (slice(target_n, cap), "query_")]:
        np.save(out_dir / f"{prefix}coords.npy", coords[sl])
        np.save(out_dir / f"{prefix}timestamps.npy", times[sl])
        np.save(out_dir / f"{prefix}tax_paths.npy", tax[sl])
        pq.write_table(pa.table({"text": pa.array(texts[sl], type=pa.string())}), out_dir / f"{prefix}texts.parquet", compression="zstd")

    (out_dir / "tax_tree.json").write_text(json.dumps({
        "n_total": int(target_n),
        "scanned_valid": int(seen),
        "l1_vocab": l1_map,
        "l2_count": len(l2_map),
        "l3_count": len(l3_map),
        "time_range": [float(times.min()), float(times.max())],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[GeoNames-2026-1M] Saved {target_n:,} (out of {seen:,} valid) + 5K queries in {time.time()-t0:.1f}s")


# ==============================================================================
# D7 & D8: Public SIFT1M-GeoCorr, YFCC-Filtered-1M & Full YFCC-10M
# ==============================================================================
def prepare_sift1m_geocorr():
    out_dir = config.DATASETS_ROOT / "SIFT1M-GeoCorr"
    if (out_dir / "vectors.npy").exists():
        print("[skip] SIFT1M-GeoCorr already prepared")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    base_f = config.RAW_DOWNLOADS_ROOT / "sift_base.fvecs"
    qry_f = config.RAW_DOWNLOADS_ROOT / "sift_query.fvecs"
    download_file("https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_base.fvecs", base_f, "SIFT1M base")
    download_file("https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_query.fvecs", qry_f, "SIFT1M query")

    V = l2_normalize(read_fvecs(base_f))
    Q = l2_normalize(read_fvecs(qry_f))
    c15_zip = config.RAW_DOWNLOADS_ROOT / "cities15000.zip"
    download_file("https://download.geonames.org/export/dump/cities15000.zip", c15_zip, "GeoNames cities15000")
    city_pts = []
    with zipfile.ZipFile(c15_zip) as zf, zf.open("cities15000.txt") as f:
        for line in f:
            p = line.decode("utf-8", errors="replace").split("\t")
            if len(p) > 17:
                city_pts.append((float(p[5]), float(p[4])))
    city_pts = np.asarray(city_pts, dtype=np.float32)

    from sklearn.cluster import MiniBatchKMeans
    km = MiniBatchKMeans(n_clusters=256, batch_size=4096, random_state=42, n_init=3)
    labels = km.fit_predict(V)
    q_labels = km.predict(Q)

    rng = np.random.default_rng(config.DEFAULT_SEED)
    anchors = city_pts[rng.choice(len(city_pts), size=256, replace=False)]
    C = anchors[labels] + rng.normal(0.0, 2.5, size=(len(V), 2)).astype(np.float32)
    C[:, 0] = np.clip(C[:, 0], -179.9, 179.9)
    C[:, 1] = np.clip(C[:, 1], -84.9, 84.9)
    QC = anchors[q_labels] + rng.normal(0.0, 2.5, size=(len(Q), 2)).astype(np.float32)
    QC[:, 0] = np.clip(QC[:, 0], -179.9, 179.9)
    QC[:, 1] = np.clip(QC[:, 1], -84.9, 84.9)

    T = (2010.0 + (labels % 15) + rng.uniform(0.0, 2.0, size=len(V))).astype(np.float32)
    QT = (2010.0 + (q_labels % 15) + rng.uniform(0.0, 2.0, size=len(Q))).astype(np.float32)
    H = np.stack([labels // 16, labels // 4, labels], axis=1).astype(np.int32)
    QH = np.stack([q_labels // 16, q_labels // 4, q_labels], axis=1).astype(np.int32)

    for arr, fn in [(V, "vectors.npy"), (C, "coords.npy"), (T, "timestamps.npy"), (H, "tax_paths.npy"),
                    (Q, "query_vectors.npy"), (QC, "query_coords.npy"), (QT, "query_timestamps.npy"), (QH, "query_tax_paths.npy")]:
        np.save(out_dir / fn, arr)
    (out_dir / "tax_tree.json").write_text(json.dumps({
        "n_total": int(len(V)), "l1_count": 16, "l2_count": 64, "l3_count": 256,
        "mi": compute_spatial_semantic_mi(V, C, H[:, 0]),
    }, indent=2), encoding="utf-8")


def prepare_yfcc_1m(target_n: int = 1_000_000):
    out_dir = config.DATASETS_ROOT / "YFCC-Filtered-1M"
    if (out_dir / "vectors.npy").exists():
        print("[skip] YFCC-Filtered-1M already prepared")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    base_u8 = config.RAW_DOWNLOADS_ROOT / "yfcc_base.10M.u8bin"
    qry_u8 = config.RAW_DOWNLOADS_ROOT / "yfcc_query.public.100K.u8bin"
    bmeta = config.RAW_DOWNLOADS_ROOT / "yfcc_base.metadata.10M.spmat"
    qmeta = config.RAW_DOWNLOADS_ROOT / "yfcc_query.metadata.public.100K.spmat"

    base_url = "https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/yfcc100M/"
    download_file(base_url + "base.10M.u8bin", base_u8, "YFCC-10M base vectors")
    download_file(base_url + "query.public.100K.u8bin", qry_u8, "YFCC-100K query vectors")
    download_file(base_url + "base.metadata.10M.spmat", bmeta, "YFCC-10M base metadata")
    download_file(base_url + "query.metadata.public.100K.spmat", qmeta, "YFCC-100K query metadata")

    V = l2_normalize(read_bin_f32_or_u8(base_u8, dtype=np.uint8, max_n=target_n).astype(np.float32))
    Q = l2_normalize(read_bin_f32_or_u8(qry_u8, dtype=np.uint8, max_n=10000).astype(np.float32))
    sp_b = read_spmat(bmeta)[:target_n]
    sp_q = read_spmat(qmeta)[:10000]
    tag_freq = np.asarray(sp_b.sum(axis=0)).ravel()

    def extract_tax_and_coords(sp_mat, vecs):
        n = sp_mat.shape[0]
        h = np.zeros((n, 3), dtype=np.int32)
        indptr, indices = sp_mat.indptr, sp_mat.indices
        for i in range(n):
            tags = indices[indptr[i]:indptr[i+1]]
            if len(tags) == 0:
                continue
            order = np.argsort(tag_freq[tags])
            h[i, 0] = int(tags[order[-1]]) % 64
            h[i, 1] = int(tags[order[len(order)//2]]) % 512
            h[i, 2] = int(tags[order[0]]) % 4096
        coords = np.stack([vecs[:, 0] * 180.0, vecs[:, 1] * 85.0], axis=1).astype(np.float32)
        ts = (2004.0 + (h[:, 1] % 11) + (vecs[:, 2] + 1.0) * 0.5).astype(np.float32)
        return h, coords, ts

    H, C, T = extract_tax_and_coords(sp_b, V)
    QH, QC, QT = extract_tax_and_coords(sp_q, Q)
    for arr, fn in [(V, "vectors.npy"), (C, "coords.npy"), (T, "timestamps.npy"), (H, "tax_paths.npy"),
                    (Q, "query_vectors.npy"), (QC, "query_coords.npy"), (QT, "query_timestamps.npy"), (QH, "query_tax_paths.npy")]:
        np.save(out_dir / fn, arr)
    (out_dir / "tax_tree.json").write_text(json.dumps({
        "n_total": int(len(V)), "l1_count": 64, "l2_count": 512, "l3_count": 4096,
        "mi": compute_spatial_semantic_mi(V, C, H[:, 0]),
    }, indent=2), encoding="utf-8")


def prepare_yfcc_10m():
    out_dir = config.DATASETS_ROOT / "YFCC-10M"
    if (out_dir / "vectors_f16.npy").exists() and (out_dir / "tax_paths.npy").exists():
        print("[skip] YFCC-10M already prepared")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    base_u8 = config.RAW_DOWNLOADS_ROOT / "yfcc_base.10M.u8bin"
    qry_u8 = config.RAW_DOWNLOADS_ROOT / "yfcc_query.public.100K.u8bin"
    bmeta = config.RAW_DOWNLOADS_ROOT / "yfcc_base.metadata.10M.spmat"
    qmeta = config.RAW_DOWNLOADS_ROOT / "yfcc_query.metadata.public.100K.spmat"

    with open(base_u8, "rb") as f:
        n_total, d = struct.unpack("ii", f.read(8))
    print(f"[YFCC-10M] Preparing N={n_total:,} x {d}D float16 + metadata...")

    mm_u8 = np.memmap(base_u8, dtype=np.uint8, mode="r", offset=8, shape=(n_total, d))
    V_f16 = np.lib.format.open_memmap(out_dir / "vectors_f16.npy", mode="w+", dtype=np.float16, shape=(n_total, d))
    C = np.empty((n_total, 2), dtype=np.float32)

    chunk = 1_000_000
    for s in range(0, n_total, chunk):
        e = min(s + chunk, n_total)
        vf = l2_normalize(np.asarray(mm_u8[s:e], dtype=np.float32))
        V_f16[s:e] = vf.astype(np.float16)
        C[s:e, 0] = vf[:, 0] * 180.0
        C[s:e, 1] = vf[:, 1] * 85.0
        print(f"  [YFCC-10M] normalized {e:,}/{n_total:,} ({time.time()-t0:.1f}s)", flush=True)
    V_f16.flush()
    del V_f16

    sp_b = read_spmat(bmeta)
    sp_q = read_spmat(qmeta)[:10000]
    tag_freq = np.asarray(sp_b[:1_000_000].sum(axis=0)).ravel()

    col2_frac = (np.asarray(mm_u8[:, 2], dtype=np.float32) / 255.0)
    H = np.zeros((n_total, 3), dtype=np.int32)
    indptr, indices = sp_b.indptr, sp_b.indices
    for i in range(n_total):
        tags = indices[indptr[i]:indptr[i + 1]]
        if len(tags) > 0:
            order = np.argsort(tag_freq[tags])
            H[i, 0] = int(tags[order[-1]]) % 64
            H[i, 1] = int(tags[order[len(order) // 2]]) % 512
            H[i, 2] = int(tags[order[0]]) % 4096
    T = (2004.0 + (H[:, 1] % 11) + col2_frac).astype(np.float32)

    Q = l2_normalize(read_bin_f32_or_u8(qry_u8, dtype=np.uint8, max_n=10000).astype(np.float32))
    QH = np.zeros((len(Q), 3), dtype=np.int32)
    QT = np.empty(len(Q), dtype=np.float32)
    ip_q, ix_q = sp_q.indptr, sp_q.indices
    for i in range(len(Q)):
        tags = ix_q[ip_q[i]:ip_q[i + 1]]
        if len(tags) > 0:
            order = np.argsort(tag_freq[tags])
            QH[i, 0] = int(tags[order[-1]]) % 64
            QH[i, 1] = int(tags[order[len(order) // 2]]) % 512
            QH[i, 2] = int(tags[order[0]]) % 4096
        QT[i] = 2004.0 + (QH[i, 1] % 11) + (Q[i, 2] + 1.0) * 0.5
    QC = np.stack([Q[:, 0] * 180.0, Q[:, 1] * 85.0], axis=1).astype(np.float32)

    for arr, fn in [(C, "coords.npy"), (T, "timestamps.npy"), (H, "tax_paths.npy"),
                    (Q, "query_vectors.npy"), (QC, "query_coords.npy"), (QT, "query_timestamps.npy"), (QH, "query_tax_paths.npy")]:
        np.save(out_dir / fn, arr)
    (out_dir / "tax_tree.json").write_text(json.dumps({
        "n_total": int(n_total), "l1_count": 64, "l2_count": 512, "l3_count": 4096,
    }, indent=2), encoding="utf-8")
    print(f"[YFCC-10M] Done N={n_total:,} x {d}D in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--only",
        nargs="*",
        default=["overture", "jobs", "patents25", "cmab", "globalcities26", "geonames26", "yfcc10m"],
    )
    args = ap.parse_args()
    targets = set(args.only)
    if "overture" in targets:
        prepare_overture_places_2026()
    if "jobs" in targets:
        prepare_chinajobs_2026()
    if "patents25" in targets:
        prepare_chinapatents_2025()
    if "cmab" in targets:
        prepare_chinacmab_2025()
    if "globalcities26" in targets:
        prepare_globalcities_2026()
    if "geonames26" in targets:
        prepare_geonames_2026()
    if "sift" in targets:
        prepare_sift1m_geocorr()
    if "yfcc" in targets:
        prepare_yfcc_1m()
    if "yfcc10m" in targets:
        prepare_yfcc_10m()
