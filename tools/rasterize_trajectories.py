from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Tuple

import numpy as np
import pandas as pd
from pyproj import Transformer
from rasterio import Affine
import rasterio
from rasterio.transform import rowcol
from scipy.ndimage import gaussian_filter

try:
    import cv2
except ImportError:
    cv2 = None


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    default_tif = repo_root / "data" / "reference.tif"
    default_data_root = repo_root / "data"
    parser = argparse.ArgumentParser(
        description="将 WGS84 轨迹点栅格化为与 1024×512 patch 对齐的密度图"
    )
    parser.add_argument(
        "--tif-path",
        type=Path,
        default=default_tif,
        help="原始带地理参考的大图路径（GeoTIFF）",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=default_data_root,
        help="数据根目录",
    )
    parser.add_argument(
        "--patch-dir",
        type=str,
        default="patches",
        help="原始影像切片目录，相对于 data_root",
    )
    parser.add_argument(
        "--traj-glob",
        type=str,
        default="data/trajectories/*.txt,data/trajectories/*.csv",
        help="逗号分隔的轨迹文件 glob 模式列表",
    )
    parser.add_argument(
        "--patch-height",
        type=int,
        default=512,
        help="切片高度，默认 512",
    )
    parser.add_argument(
        "--patch-width",
        type=int,
        default=1024,
        help="切片宽度，默认 1024",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=None,
        help="兼容旧参数：若设置则同时覆盖高和宽",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=2_000_000,
        help="读取轨迹时的 pandas chunk 行数",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=2.5,
        help="默认高斯平滑 sigma；设为 0 可关闭平滑",
    )
    parser.add_argument(
        "--point-sigma",
        type=float,
        default=None,
        help="点密度单独使用的高斯平滑 sigma；不设置则沿用 --sigma",
    )
    parser.add_argument(
        "--log-scale",
        type=float,
        default=1000.0,
        help="log1p 归一化的缩放因子，越大保留越多高值差异",
    )
    parser.add_argument(
        "--line-density",
        action="store_true",
        help="是否同时生成线密度（相邻点连线累积），用于第五通道",
    )
    parser.add_argument(
        "--line-gate-by-point",
        action="store_true",
        help="用点密度约束线密度：line = line * point_norm，降低无点支撑区域的长线响应",
    )
    parser.add_argument(
        "--line-gate-floor",
        type=float,
        default=0.0,
        help="线密度点约束的保底权重，0 表示完全按 point_norm 缩放",
    )
    parser.add_argument(
        "--line-max-gap-min",
        type=float,
        default=10.0,
        help="线密度仅连接时间间隔不超过该阈值（分钟）的相邻轨迹点，默认 10",
    )
    parser.add_argument(
        "--line-max-dist-m",
        type=float,
        default=0.0,
        help="线密度仅连接空间距离不超过该阈值（米）的相邻轨迹点；0 表示不限制",
    )
    parser.add_argument(
        "--line-max-speed-mps",
        type=float,
        default=0.0,
        help="线密度仅连接速度不超过该阈值（米/秒）的相邻轨迹点；0 表示不限制",
    )
    parser.add_argument(
        "--point-max-speed-kmh",
        type=float,
        default=0.0,
        help="点密度局部速度过滤：同一 uid 相邻点速度超过该阈值(km/h)时，两端点都不计入点/线密度；0 表示不启用",
    )
    parser.add_argument(
        "--point-speed-max-gap-min",
        type=float,
        default=0.0,
        help="点速度过滤的最大相邻时间间隔（分钟）；超过该间隔则切断轨迹且不做速度删点判断，0 表示不限制",
    )
    parser.add_argument(
        "--point-export-path",
        type=Path,
        default=None,
        help="可选：导出最终保留的轨迹点 CSV，字段为 uid,time,lon,lat,col,row，便于 QGIS 加载",
    )
    parser.add_argument(
        "--stack-4ch",
        action="store_true",
        help="是否生成 BGR+T 四通道 PNG（依赖 opencv-python）",
    )
    parser.add_argument(
        "--stack-dir",
        type=str,
        default="images",
        help="堆叠影像输出目录，相对于 data_root",
    )
    parser.add_argument(
        "--name-suffix",
        type=str,
        default="processed",
        help="输出目录后缀，用于区分不同切片设置",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="若输出已存在，是否覆盖",
    )
    parser.add_argument(
        "--direction-bins",
        type=int,
        default=8,
        help="主方向占比图的方向分箱数量，默认 8",
    )
    parser.add_argument(
        "--cci-radius",
        type=int,
        default=12,
        help="局部群体集体性图的窗口半径（像素），默认 12",
    )
    parser.add_argument(
        "--cci-stride",
        type=int,
        default=8,
        help="局部群体集体性图的采样步长（像素），默认 8",
    )
    parser.add_argument(
        "--cci-k",
        type=int,
        default=5,
        help="局部群体集体性计算时的 KNN 邻居数，默认 5",
    )
    parser.add_argument(
        "--cci-min-lines",
        type=int,
        default=4,
        help="局部群体集体性计算的最少短程线条数，默认 4",
    )
    parser.add_argument(
        "--cci-max-lines",
        type=int,
        default=24,
        help="单个局部窗口参与 CCI 计算的最多短程线条数，默认 24",
    )
    return parser.parse_args()


def collect_patch_map(patch_root: Path) -> Dict[Tuple[int, int], str]:
    patch_map: Dict[Tuple[int, int], str] = {}
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        for p in patch_root.glob(ext):
            stem = p.stem
            parts = stem.split("_")
            if len(parts) < 3:
                continue
            try:
                col = int(parts[-2])
                row = int(parts[-1])
            except ValueError:
                continue
            patch_map[(col, row)] = stem
    if not patch_map:
        raise RuntimeError(f"未在 {patch_root} 找到符合命名规则的 patch")
    print(f"[INFO] 收集到 {len(patch_map)} 个 patch")
    return patch_map


def get_affine(tif_path: Path):
    with rasterio.open(tif_path) as ds:
        transform = ds.transform
        crs = ds.crs
        width, height = ds.width, ds.height
    return transform, crs, width, height


def get_transformer(tif_crs):
    return Transformer.from_crs("EPSG:4326", tif_crs, always_xy=True)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def open_memmap(raw_dir: Path, stem: str, patch_h: int, patch_w: int) -> np.memmap:
    ensure_dir(raw_dir)
    fpath = raw_dir / f"{stem}.npy"
    if fpath.exists():
        return np.load(fpath, mmap_mode="r+")
    arr = np.lib.format.open_memmap(
        fpath, mode="w+", dtype="uint32", shape=(patch_h, patch_w)
    )
    arr[:] = 0
    return arr


def build_offsets(patch_map: Dict[Tuple[int, int], str]):
    col_offsets = sorted({col for col, _ in patch_map.keys()})
    row_offsets = sorted({row for _, row in patch_map.keys()})
    return col_offsets, row_offsets


def candidate_offsets(offsets: List[int], coord: int, patch_size: int) -> List[int]:
    import bisect

    if not offsets:
        return []
    idx = bisect.bisect_right(offsets, coord) - 1
    if idx < 0:
        return []
    cand: List[int] = []
    curr = offsets[idx]
    if curr <= coord < curr + patch_size:
        cand.append(curr)
    if idx > 0:
        prev = offsets[idx - 1]
        if prev <= coord < prev + patch_size:
            cand.append(prev)
    return cand


def seconds_between(curr_ts, prev_ts) -> float:
    gap = curr_ts - prev_ts
    if isinstance(gap, np.timedelta64):
        return float(gap / np.timedelta64(1, "s"))
    return gap.total_seconds()


def haversine_distance_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:

    radius_m = 6_371_008.8
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi * 0.5) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda * 0.5) ** 2
    )
    return 2.0 * radius_m * math.asin(min(1.0, math.sqrt(a)))


def point_record_too_fast(
    prev_record: Dict[str, Any],
    curr_record: Dict[str, Any],
    max_speed_kmh: float,
) -> bool:
    if max_speed_kmh <= 0:
        return False
    gap_seconds = seconds_between(curr_record["ts"], prev_record["ts"])
    if gap_seconds <= 0:
        return False
    dist_m = haversine_distance_m(
        float(prev_record["lon"]),
        float(prev_record["lat"]),
        float(curr_record["lon"]),
        float(curr_record["lat"]),
    )
    speed_kmh = (dist_m / gap_seconds) * 3.6
    return speed_kmh > max_speed_kmh


def open_point_memmaps(
    record: Dict[str, Any],
    raw_dir: Path,
    patch_h: int,
    patch_w: int,
    mem_cache: Dict[str, np.memmap],
) -> None:
    for stem, local_col, local_row in record["points"]:
        if stem not in mem_cache:
            mem_cache[stem] = open_memmap(raw_dir, stem, patch_h, patch_w)
        mem_cache[stem][local_row, local_col] += 1


def draw_line_between_records(
    prev_record: Dict[str, Any],
    curr_record: Dict[str, Any],
    line_raw_dir: Path,
    line_cache: Dict[str, np.memmap],
    patch_h: int,
    patch_w: int,
    line_max_gap_sec: float,
    line_max_dist_m: float,
    line_max_speed_mps: float,
    line_pixel_size_m: float,
    patch_segments: DefaultDict[str, List[Tuple[int, int, int, int, float, float]]] = None,
) -> None:
    if line_raw_dir is None:
        return
    gap_seconds = seconds_between(curr_record["ts"], prev_record["ts"])
    if not (0 <= gap_seconds <= line_max_gap_sec):
        return

    prev_by_stem = {stem: (c, r) for stem, c, r in prev_record["points"]}
    for stem, local_col, local_row in curr_record["points"]:
        prev = prev_by_stem.get(stem)
        if prev is None:
            continue
        dx = float(local_col - prev[0])
        dy = float(local_row - prev[1])
        dist_m = math.hypot(dx, dy) * line_pixel_size_m
        if line_max_dist_m > 0 and dist_m > line_max_dist_m:
            continue
        if line_max_speed_mps > 0:
            if gap_seconds <= 0:
                if dist_m > 0:
                    continue
            elif dist_m / gap_seconds > line_max_speed_mps:
                continue
        if stem not in line_cache:
            line_cache[stem] = open_memmap(line_raw_dir, stem, patch_h, patch_w)
        draw_line(line_cache[stem], prev[1], prev[0], local_row, local_col)
        if patch_segments is not None:
            patch_segments[stem].append(
                (prev[1], prev[0], local_row, local_col, dx, dy)
            )


def finalize_point_record(
    record: Dict[str, Any],
    raw_dir: Path,
    patch_h: int,
    patch_w: int,
    mem_cache: Dict[str, np.memmap],
    line_raw_dir: Path,
    line_cache: Dict[str, np.memmap],
    line_max_gap_sec: float,
    line_max_dist_m: float,
    line_max_speed_mps: float,
    line_pixel_size_m: float,
    patch_segments: DefaultDict[str, List[Tuple[int, int, int, int, float, float]]] = None,
    point_speed_stats: Dict[str, int] = None,
    point_export_writer: Any = None,
) -> None:
    if record.get("bad", False):
        if point_speed_stats is not None:
            point_speed_stats["dropped_points"] += 1
        return

    open_point_memmaps(record, raw_dir, patch_h, patch_w, mem_cache)
    if point_speed_stats is not None:
        point_speed_stats["kept_points"] += 1
    if point_export_writer is not None:
        point_export_writer.writerow([
            record["uid"],
            pd.Timestamp(record["ts"]).strftime("%Y-%m-%d %H:%M:%S"),
            f"{float(record['lon']):.8f}",
            f"{float(record['lat']):.8f}",
            record["col"],
            record["row"],
        ])

    line_prev = record.get("line_prev")
    if line_prev is not None and not line_prev.get("bad", False):
        draw_line_between_records(
            line_prev,
            record,
            line_raw_dir,
            line_cache,
            patch_h,
            patch_w,
            line_max_gap_sec,
            line_max_dist_m,
            line_max_speed_mps,
            line_pixel_size_m,
            patch_segments,
        )


def flush_point_speed_state(
    point_speed_state: Dict[str, Dict[str, Any]],
    raw_dir: Path,
    patch_h: int,
    patch_w: int,
    line_raw_dir: Path,
    line_cache: Dict[str, np.memmap],
    line_max_gap_min: float,
    line_max_dist_m: float,
    line_max_speed_mps: float,
    line_pixel_size_m: float,
    patch_segments: DefaultDict[str, List[Tuple[int, int, int, int, float, float]]] = None,
    point_speed_stats: Dict[str, int] = None,
    point_export_writer: Any = None,
) -> None:
    mem_cache: Dict[str, np.memmap] = {}
    line_max_gap_sec = max(float(line_max_gap_min), 0.0) * 60.0
    for record in point_speed_state.values():
        finalize_point_record(
            record,
            raw_dir,
            patch_h,
            patch_w,
            mem_cache,
            line_raw_dir,
            line_cache,
            line_max_gap_sec,
            line_max_dist_m,
            line_max_speed_mps,
            line_pixel_size_m,
            patch_segments,
            point_speed_stats,
            point_export_writer,
        )
    point_speed_state.clear()


def append_counts(
    cols: np.ndarray,
    rows: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
    uids: np.ndarray,
    ts_values: np.ndarray,
    patch_map: Dict[Tuple[int, int], str],
    raw_dir: Path,
    patch_h: int,
    patch_w: int,
    col_offsets: List[int],
    row_offsets: List[int],
    line_raw_dir: Path = None,
    line_cache: Dict[str, np.memmap] = None,
    last_point: Dict[str, Tuple[pd.Timestamp, List[Tuple[str, int, int]]]] = None,
    line_max_gap_min: float = 10.0,
    line_max_dist_m: float = 0.0,
    line_max_speed_mps: float = 0.0,
    line_pixel_size_m: float = 1.0,
    patch_segments: DefaultDict[str, List[Tuple[int, int, int, int, float, float]]] = None,
    point_max_speed_kmh: float = 0.0,
    point_speed_max_gap_min: float = 0.0,
    point_speed_state: Dict[str, Dict[str, Any]] = None,
    point_speed_stats: Dict[str, int] = None,
    point_export_writer: Any = None,
):


    mem_cache: Dict[str, np.memmap] = {}
    if last_point is None:
        last_point = {}
    line_max_gap_sec = max(float(line_max_gap_min), 0.0) * 60.0
    use_point_speed_filter = point_max_speed_kmh > 0
    point_speed_max_gap_sec = max(float(point_speed_max_gap_min), 0.0) * 60.0

    for col, row, lon, lat, uid, ts in zip(cols, rows, lons, lats, uids, ts_values):
        col_cands = candidate_offsets(col_offsets, int(col), patch_w)
        row_cands = candidate_offsets(row_offsets, int(row), patch_h)
        if not col_cands or not row_cands:
            continue
        current_points: List[Tuple[str, int, int]] = []
        for row_off in row_cands:
            for col_off in col_cands:
                stem = patch_map.get((col_off, row_off))
                if stem is None:
                    continue
                local_col = int(col) - col_off
                local_row = int(row) - row_off
                if not (0 <= local_col < patch_w and 0 <= local_row < patch_h):
                    continue
                if not use_point_speed_filter:
                    if stem not in mem_cache:
                        mem_cache[stem] = open_memmap(raw_dir, stem, patch_h, patch_w)
                    mem_cache[stem][local_row, local_col] += 1
                current_points.append((stem, local_col, local_row))

        if use_point_speed_filter:
            if current_points:
                if point_speed_state is None:
                    raise RuntimeError("point_speed_state is required when point_max_speed_kmh > 0")
                uid_key = str(uid)
                curr_record = {
                    "uid": uid_key,
                    "ts": ts,
                    "lon": float(lon),
                    "lat": float(lat),
                    "col": int(col),
                    "row": int(row),
                    "points": current_points,
                    "bad": False,
                    "line_prev": None,
                }
                if point_speed_stats is not None:
                    point_speed_stats["candidate_points"] += 1
                prev_record = point_speed_state.get(uid_key)
                if prev_record is None:
                    point_speed_state[uid_key] = curr_record
                    continue

                gap_seconds = seconds_between(curr_record["ts"], prev_record["ts"])
                gap_cut = gap_seconds < 0 or (
                    point_speed_max_gap_sec > 0
                    and gap_seconds > point_speed_max_gap_sec
                )
                if gap_cut:
                    too_fast = False
                    if point_speed_stats is not None:
                        point_speed_stats["gap_cut_pairs"] += 1
                else:
                    too_fast = point_record_too_fast(
                        prev_record,
                        curr_record,
                        point_max_speed_kmh,
                    )
                if too_fast:
                    prev_record["bad"] = True
                    curr_record["bad"] = True
                    if point_speed_stats is not None:
                        point_speed_stats["fast_pairs"] += 1

                finalize_point_record(
                    prev_record,
                    raw_dir,
                    patch_h,
                    patch_w,
                    mem_cache,
                    line_raw_dir,
                    line_cache,
                    line_max_gap_sec,
                    line_max_dist_m,
                    line_max_speed_mps,
                    line_pixel_size_m,
                    patch_segments,
                    point_speed_stats,
                    point_export_writer,
                )
                if (
                    line_raw_dir is not None
                    and (not prev_record.get("bad", False))
                    and (not too_fast)
                    and (not gap_cut)
                ):
                    curr_record["line_prev"] = prev_record
                point_speed_state[uid_key] = curr_record
            continue


        if line_raw_dir is not None and current_points:
            prev_record = last_point.get(uid)
            if prev_record is not None:
                prev_ts, prev_points = prev_record
                gap = ts - prev_ts
                if isinstance(gap, np.timedelta64):
                    gap_seconds = float(gap / np.timedelta64(1, "s"))
                else:
                    gap_seconds = gap.total_seconds()
                if 0 <= gap_seconds <= line_max_gap_sec:
                    prev_by_stem = {stem: (c, r) for stem, c, r in prev_points}
                    for stem, local_col, local_row in current_points:
                        prev = prev_by_stem.get(stem)
                        if prev:
                            dx = float(local_col - prev[0])
                            dy = float(local_row - prev[1])
                            dist_m = math.hypot(dx, dy) * line_pixel_size_m
                            if line_max_dist_m > 0 and dist_m > line_max_dist_m:
                                continue
                            if line_max_speed_mps > 0:
                                if gap_seconds <= 0:
                                    if dist_m > 0:
                                        continue
                                elif dist_m / gap_seconds > line_max_speed_mps:
                                    continue
                            if stem not in line_cache:
                                line_cache[stem] = open_memmap(line_raw_dir, stem, patch_h, patch_w)
                            draw_line(line_cache[stem], prev[1], prev[0], local_row, local_col)
                            if patch_segments is not None:
                                patch_segments[stem].append(
                                    (prev[1], prev[0], local_row, local_col, dx, dy)
                                )
            last_point[uid] = (ts, current_points)


def process_traj_file(
    fpath: Path,
    transformer: Transformer,
    transform: Affine,
    width: int,
    height: int,
    patch_map: Dict[Tuple[int, int], str],
    raw_dir: Path,
    patch_h: int,
    patch_w: int,
    col_offsets: List[int],
    row_offsets: List[int],
    chunk_size: int,
    line_raw_dir: Path = None,
    line_cache: Dict[str, np.memmap] = None,
    last_point: Dict[str, Tuple[pd.Timestamp, List[Tuple[str, int, int]]]] = None,
    line_max_gap_min: float = 10.0,
    line_max_dist_m: float = 0.0,
    line_max_speed_mps: float = 0.0,
    line_pixel_size_m: float = 1.0,
    patch_segments: DefaultDict[str, List[Tuple[int, int, int, int, float, float]]] = None,
    point_max_speed_kmh: float = 0.0,
    point_speed_max_gap_min: float = 0.0,
    point_speed_state: Dict[str, Dict[str, Any]] = None,
    point_speed_stats: Dict[str, int] = None,
    point_export_writer: Any = None,
):

    is_csv = fpath.suffix.lower() == ".csv"
    names = ["uid", "lon", "lat", "time"] if is_csv else ["uid", "time", "lon", "lat"]
    if last_point is None:
        last_point = {}
    total = 0

    read_kwargs = dict(
        filepath_or_buffer=fpath,
        chunksize=chunk_size,
    )
    if is_csv:
        read_kwargs.update(header=0)
    else:
        read_kwargs.update(header=None, names=names)

    for chunk in pd.read_csv(**read_kwargs):

        if is_csv:
            chunk = chunk.rename(columns={chunk.columns[0]: "uid", chunk.columns[1]: "lon", chunk.columns[2]: "lat", chunk.columns[3]: "time"})

        chunk["lon"] = pd.to_numeric(chunk["lon"].astype(str).str.strip(), errors="coerce")
        chunk["lat"] = pd.to_numeric(chunk["lat"].astype(str).str.strip(), errors="coerce")


        if is_csv:
            chunk["ts"] = pd.to_datetime(chunk["time"].astype(str).str.strip(), format="%Y%m%d%H%M%S", errors="coerce")
        else:
            chunk["ts"] = pd.to_datetime(chunk["time"].astype(str).str.strip(), format="%Y-%m-%d %H:%M:%S", errors="coerce")
        chunk = chunk.dropna(subset=["lon", "lat", "ts"])

        chunk = chunk.sort_values(by=["uid", "ts"])
        if chunk.empty:
            continue
        xs, ys = transformer.transform(chunk["lon"].values, chunk["lat"].values)
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        finite_mask = np.isfinite(xs) & np.isfinite(ys)
        if not finite_mask.any():
            continue
        xs = xs[finite_mask]
        ys = ys[finite_mask]

        rr, cc = rowcol(transform, xs, ys)
        rr = np.asarray(rr, dtype=np.int64)
        cc = np.asarray(cc, dtype=np.int64)
        inside = (cc >= 0) & (cc < width) & (rr >= 0) & (rr < height)
        if inside.any():
            append_counts(
                cols=cc[inside],
                rows=rr[inside],
                lons=chunk["lon"].values[finite_mask][inside],
                lats=chunk["lat"].values[finite_mask][inside],
                uids=chunk["uid"].values[finite_mask][inside],
                ts_values=chunk["ts"].values[finite_mask][inside],
                patch_map=patch_map,
                raw_dir=raw_dir,
                patch_h=patch_h,
                patch_w=patch_w,
                col_offsets=col_offsets,
                row_offsets=row_offsets,
                line_raw_dir=line_raw_dir,
                line_cache=line_cache,
                last_point=last_point,
                line_max_gap_min=line_max_gap_min,
                line_max_dist_m=line_max_dist_m,
                line_max_speed_mps=line_max_speed_mps,
                line_pixel_size_m=line_pixel_size_m,
                patch_segments=patch_segments,
                point_max_speed_kmh=point_max_speed_kmh,
                point_speed_max_gap_min=point_speed_max_gap_min,
                point_speed_state=point_speed_state,
                point_speed_stats=point_speed_stats,
                point_export_writer=point_export_writer,
            )
        total += len(chunk)
    print(f"[INFO] 处理 {fpath.name} 完成，共 {total} 行")


def normalize_density(arr: np.ndarray, sigma: float, log_scale: float) -> np.ndarray:
    data = arr.astype(np.float32)
    if sigma > 0:
        data = gaussian_filter(data, sigma=sigma)
    if data.max() <= 0:
        return np.zeros_like(data, dtype=np.uint8)
    data = np.log1p(data * log_scale)
    data /= data.max()
    data = (data * 255).astype(np.uint8)
    return data


def write_raster(
    out_path: Path,
    data: np.ndarray,
    base_transform: Affine,
    offset: Tuple[int, int],
    crs,
):
    ensure_dir(out_path.parent)
    col_off, row_off = offset
    transform = base_transform * Affine.translation(col_off, row_off)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=data.dtype,
        crs=crs,
        transform=transform,
        compress="lzw",
    ) as dst:
        dst.write(data, 1)


def draw_line(arr: np.ndarray, r0: int, c0: int, r1: int, c1: int):

    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc
    r, c = r0, c0
    while True:
        if 0 <= r < arr.shape[0] and 0 <= c < arr.shape[1]:
            arr[r, c] += 1
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc


def direction_bin(dx: float, dy: float, num_bins: int) -> int:
    theta = math.atan2(dy, dx)
    theta = theta % math.pi
    bin_size = math.pi / float(num_bins)
    return min(int(theta / bin_size), num_bins - 1)


def compute_direction_ratio_map(
    segments: List[Tuple[int, int, int, int, float, float]],
    patch_h: int,
    patch_w: int,
    num_bins: int,
    sigma: float,
) -> np.ndarray:
    if not segments:
        return np.zeros((patch_h, patch_w), dtype=np.uint8)
    dir_counts = np.zeros((patch_h, patch_w, num_bins), dtype=np.float32)
    for r0, c0, r1, c1, dx, dy in segments:
        b = direction_bin(dx, dy, num_bins)
        draw_line(dir_counts[:, :, b], r0, c0, r1, c1)
    if sigma > 0:
        for b in range(num_bins):
            dir_counts[:, :, b] = gaussian_filter(dir_counts[:, :, b], sigma=sigma)
    total = dir_counts.sum(axis=2)
    dominant = dir_counts.max(axis=2)
    ratio = dominant / np.maximum(total, 1e-6)
    ratio[total <= 0] = 0.0
    return np.clip(ratio * 255.0, 0, 255).astype(np.uint8)


def compute_local_cci_map(
    segments: List[Tuple[int, int, int, int, float, float]],
    patch_h: int,
    patch_w: int,
    radius: int,
    stride: int,
    k: int,
    min_lines: int,
    max_lines: int,
    sigma: float,
) -> np.ndarray:
    if not segments:
        return np.zeros((patch_h, patch_w), dtype=np.uint8)

    seg_arr = np.asarray(segments, dtype=np.float32)
    mids = np.stack(
        [(seg_arr[:, 0] + seg_arr[:, 2]) * 0.5, (seg_arr[:, 1] + seg_arr[:, 3]) * 0.5],
        axis=1,
    )
    vecs = seg_arr[:, 4:6]
    vec_norm = np.linalg.norm(vecs, axis=1)
    valid = vec_norm > 1e-6
    if not np.any(valid):
        return np.zeros((patch_h, patch_w), dtype=np.uint8)
    mids = mids[valid]
    vecs = vecs[valid]
    vec_norm = vec_norm[valid]

    centers_r = list(range(0, patch_h, max(1, stride)))
    centers_c = list(range(0, patch_w, max(1, stride)))
    coarse = np.zeros((len(centers_r), len(centers_c)), dtype=np.float32)

    for ir, center_r in enumerate(centers_r):
        dr = np.abs(mids[:, 0] - center_r)
        for ic, center_c in enumerate(centers_c):
            mask = (dr <= radius) & (np.abs(mids[:, 1] - center_c) <= radius)
            idx = np.flatnonzero(mask)
            if idx.size < min_lines:
                continue
            if idx.size > max_lines:
                dist_center = (mids[idx, 0] - center_r) ** 2 + (mids[idx, 1] - center_c) ** 2
                idx = idx[np.argsort(dist_center)[:max_lines]]

            curX = mids[idx]
            curV = vecs[idx]
            n = curX.shape[0]
            if n < min_lines:
                continue

            diff = curX[:, None, :] - curX[None, :, :]
            distance_matrix = np.sqrt(np.sum(diff * diff, axis=2))

            norms = np.linalg.norm(curV, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-6)
            similarity = np.abs((curV @ curV.T) / (norms @ norms.T))
            np.fill_diagonal(similarity, 0.0)

            neighbours = np.zeros((n, n), dtype=np.float32)
            nn_k = min(k, n - 1)
            if nn_k <= 0:
                continue
            order = np.argsort(distance_matrix, axis=1)[:, 1:nn_k + 1]
            row_ids = np.arange(n)[:, None]
            neighbours[row_ids, order] = 1.0

            W = similarity * neighbours
            if not np.any(W):
                continue

            z = 0.5 / float(nn_k)
            try:
                Z = np.linalg.inv(np.eye(n, dtype=np.float32) - z * W) - np.eye(n, dtype=np.float32)
            except np.linalg.LinAlgError:
                continue
            phi = float(np.mean(np.sum(Z, axis=1)))
            coarse[ir, ic] = max(phi, 0.0)

    if coarse.max() > 0:
        coarse /= coarse.max()
    cci = np.repeat(np.repeat(coarse, max(1, stride), axis=0), max(1, stride), axis=1)
    cci = cci[:patch_h, :patch_w]
    if sigma > 0:
        cci = gaussian_filter(cci, sigma=max(sigma * 0.5, 0.5))
    return np.clip(cci * 255.0, 0, 255).astype(np.uint8)


def maybe_stack_4ch(
    img_root: Path,
    out_root: Path,
    stem: str,
    traj: np.ndarray,
    overwrite: bool,
):
    if cv2 is None:
        print("[WARN] 未安装 opencv-python，跳过 4 通道叠加")
        return
    src_img_path = img_root / f"{stem}.png"
    if not src_img_path.exists():
        return
    out_path = out_root / f"{stem}.png"
    if out_path.exists() and not overwrite:
        return
    img = cv2.imread(str(src_img_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return
    if img.shape[:2] != traj.shape[:2]:
        print(f"[WARN] 尺寸不符，跳过 {stem}")
        return
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        img = img[:, :, :3]
    stack = np.dstack([img, traj])
    ensure_dir(out_root)
    cv2.imwrite(str(out_path), stack)


def maybe_stack_multich(
    img_root: Path,
    out_root: Path,
    stem: str,
    extra_channels: List[np.ndarray],
    overwrite: bool,
):

    src_img_path = img_root / f"{stem}.png"
    if not src_img_path.exists():
        return
    out_path = out_root / f"{stem}.npy"
    if out_path.exists() and not overwrite:
        return
    img = cv2.imread(str(src_img_path), cv2.IMREAD_UNCHANGED) if cv2 else None
    if img is None:
        print(f"[WARN] 读取失败，跳过 {stem}")
        return
    if any(img.shape[:2] != ch.shape[:2] for ch in extra_channels):
        print(f"[WARN] 尺寸不符或读取失败，跳过 {stem}")
        return
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        img = img[:, :, :3]
    stack = np.dstack([img] + extra_channels)
    ensure_dir(out_root)
    np.save(out_path, stack)


def main():
    args = parse_args()
    if args.patch_size:
        args.patch_height = args.patch_size
        args.patch_width = args.patch_size
    data_root = args.data_root.resolve()
    patch_root = data_root / args.patch_dir
    patch_map = collect_patch_map(patch_root)
    col_offsets, row_offsets = build_offsets(patch_map)
    transform, crs, width, height = get_affine(args.tif_path)
    transformer = get_transformer(crs)
    pixel_size_m = (abs(float(transform.a)) + abs(float(transform.e))) * 0.5

    suffix = args.name_suffix
    raw_dir = data_root / f"traj_rasters_raw_{suffix}"
    out_dir = data_root / f"traj_rasters_{suffix}"
    line_raw_dir = (
        data_root / f"traj_rasters_line_raw_{suffix}" if args.line_density else None
    )
    out_dir_line = (
        data_root / f"traj_rasters_line_{suffix}" if args.line_density else None
    )
    out_dir_dir = data_root / f"traj_rasters_dirratio_{suffix}" if args.line_density else None
    out_dir_cci = data_root / f"traj_rasters_cci_{suffix}" if args.line_density else None
    stack_dir = data_root / f"{args.stack_dir}_{suffix}"


    traj_files: List[Path] = []
    for pattern in args.traj_glob.split(","):
        traj_files.extend(sorted(Path().glob(pattern)))
    traj_files = [p for p in traj_files if p.is_file()]
    if not traj_files:
        raise RuntimeError(f"未找到轨迹文件，检查模式：{args.traj_glob}")
    print(f"[INFO] 将处理 {len(traj_files)} 个轨迹文件")
    if args.line_density:
        print(
            "[INFO] 线密度过滤："
            f"gap<={args.line_max_gap_min}min, "
            f"dist<={args.line_max_dist_m}m(0=不限制), "
            f"speed<={args.line_max_speed_mps}m/s(0=不限制), "
            f"pixel_size≈{pixel_size_m:.3f}m"
        )
        if args.line_gate_by_point:
            print(f"[INFO] 线密度点约束：enabled, floor={args.line_gate_floor}")
    point_speed_state: Dict[str, Dict[str, Any]] = {} if args.point_max_speed_kmh > 0 else None
    point_speed_stats = (
        {
            "candidate_points": 0,
            "gap_cut_pairs": 0,
            "fast_pairs": 0,
            "kept_points": 0,
            "dropped_points": 0,
        }
        if args.point_max_speed_kmh > 0
        else None
    )
    if args.point_max_speed_kmh > 0:
        gap_desc = (
            f", gap>{args.point_speed_max_gap_min}min 先切断"
            if args.point_speed_max_gap_min > 0
            else ""
        )
        print(
            "[INFO] 点密度局部速度过滤："
            f"speed>{args.point_max_speed_kmh}km/h 的相邻点对两端点都丢弃"
            f"{gap_desc}, 距离=WGS84 haversine"
        )
    point_export_handle = None
    point_export_writer = None
    if args.point_export_path is not None:
        point_export_path = args.point_export_path.resolve()
        if point_export_path.exists() and not args.overwrite:
            raise RuntimeError(f"导出点 CSV 已存在，若要覆盖请加 --overwrite：{point_export_path}")
        ensure_dir(point_export_path.parent)
        point_export_handle = point_export_path.open("w", newline="", encoding="utf-8")
        point_export_writer = csv.writer(point_export_handle)
        point_export_writer.writerow(["uid", "time", "lon", "lat", "col", "row"])
        print(f"[INFO] 将导出过滤后保留轨迹点：{point_export_path}")
    point_sigma = args.sigma if args.point_sigma is None else args.point_sigma
    print(f"[INFO] 平滑参数：point_sigma={point_sigma}, line/dir/cci_sigma={args.sigma}")
    line_cache: Dict[str, np.memmap] = {} if args.line_density else None

    last_point: Dict[str, Tuple[pd.Timestamp, List[Tuple[str, int, int]]]] = {} if args.line_density else None
    patch_segments: DefaultDict[str, List[Tuple[int, int, int, int, float, float]]] = defaultdict(list) if args.line_density else None

    for fpath in traj_files:
        process_traj_file(
            fpath=fpath,
            transformer=transformer,
            transform=transform,
            width=width,
            height=height,
            patch_map=patch_map,
            raw_dir=raw_dir,
            patch_h=args.patch_height,
            patch_w=args.patch_width,
            col_offsets=col_offsets,
            row_offsets=row_offsets,
            chunk_size=args.chunk_size,
            line_raw_dir=line_raw_dir,
            line_cache=line_cache,
            last_point=last_point,
            line_max_gap_min=args.line_max_gap_min,
            line_max_dist_m=args.line_max_dist_m,
            line_max_speed_mps=args.line_max_speed_mps,
            line_pixel_size_m=pixel_size_m,
            patch_segments=patch_segments,
            point_max_speed_kmh=args.point_max_speed_kmh,
            point_speed_max_gap_min=args.point_speed_max_gap_min,
            point_speed_state=point_speed_state,
            point_speed_stats=point_speed_stats,
            point_export_writer=point_export_writer,
        )

    if point_speed_state is not None:
        flush_point_speed_state(
            point_speed_state,
            raw_dir,
            args.patch_height,
            args.patch_width,
            line_raw_dir,
            line_cache,
            args.line_max_gap_min,
            args.line_max_dist_m,
            args.line_max_speed_mps,
            pixel_size_m,
            patch_segments,
            point_speed_stats,
            point_export_writer,
        )
        print(
            "[INFO] 点速度过滤统计："
            f"候选点={point_speed_stats['candidate_points']}, "
            f"时间切断相邻点对={point_speed_stats['gap_cut_pairs']}, "
            f"高速相邻点对={point_speed_stats['fast_pairs']}, "
            f"保留点={point_speed_stats['kept_points']}, "
            f"丢弃点={point_speed_stats['dropped_points']}"
        )
    if point_export_handle is not None:
        point_export_handle.close()


    for key, stem in patch_map.items():
        raw_path = raw_dir / f"{stem}.npy"
        if not raw_path.exists():
            continue
        raw = np.load(raw_path)
        traj = normalize_density(raw, sigma=point_sigma, log_scale=args.log_scale)
        out_path = out_dir / f"{stem}_traj.tif"
        if args.overwrite or (not out_path.exists()):
            write_raster(out_path, traj, transform, key, crs)
        if args.line_density:
            raw_line_path = line_raw_dir / f"{stem}.npy"
            if raw_line_path.exists():
                raw_line = np.load(raw_line_path)
                traj_line = normalize_density(raw_line, sigma=args.sigma, log_scale=args.log_scale)
                if args.line_gate_by_point:
                    point_weight = traj.astype(np.float32) / 255.0
                    if args.line_gate_floor > 0:
                        point_weight = args.line_gate_floor + (1.0 - args.line_gate_floor) * point_weight
                    traj_line = np.clip(traj_line.astype(np.float32) * point_weight, 0, 255).astype(np.uint8)
                out_path_line = out_dir_line / f"{stem}_traj_line.tif"
                if args.overwrite or (not out_path_line.exists()):
                    write_raster(out_path_line, traj_line, transform, key, crs)
                dir_ratio = compute_direction_ratio_map(
                    patch_segments.get(stem, []),
                    args.patch_height,
                    args.patch_width,
                    args.direction_bins,
                    args.sigma,
                )
                cci_map = compute_local_cci_map(
                    patch_segments.get(stem, []),
                    args.patch_height,
                    args.patch_width,
                    args.cci_radius,
                    args.cci_stride,
                    args.cci_k,
                    args.cci_min_lines,
                    args.cci_max_lines,
                    args.sigma,
                )
                out_path_dir = out_dir_dir / f"{stem}_traj_dirratio.tif"
                out_path_cci = out_dir_cci / f"{stem}_traj_cci.tif"
                if args.overwrite or (not out_path_dir.exists()):
                    write_raster(out_path_dir, dir_ratio, transform, key, crs)
                if args.overwrite or (not out_path_cci.exists()):
                    write_raster(out_path_cci, cci_map, transform, key, crs)
                maybe_stack_multich(
                    patch_root,
                    stack_dir,
                    stem,
                    [traj, traj_line, dir_ratio, cci_map],
                    overwrite=args.overwrite,
                )
            else:

                if args.stack_4ch:
                    maybe_stack_4ch(patch_root, stack_dir, stem, traj, overwrite=args.overwrite)
        else:
            if args.stack_4ch:
                maybe_stack_4ch(patch_root, stack_dir, stem, traj, overwrite=args.overwrite)
    print("[INFO] 轨迹密度生成完成")


if __name__ == "__main__":
    main()
