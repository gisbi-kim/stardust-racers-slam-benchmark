"""Align and evaluate a 3D SLAM trajectory against Stardust Racers OSM 2D GT + official 3D specs.

Usage examples:
  python eval_slam_2d.py --traj my_slam_tum.txt --track photon --up-axis auto
  python eval_slam_2d.py --traj poses.npy --track photon --up-axis y --out results/overlay.png
  python eval_slam_2d.py --demo-synthetic
"""
import argparse
import csv
import json
import math
import os
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GT_DIR = os.path.join(BASE_DIR, "gt")


def load_gt_track(track: str):
    key = "photon_yellow" if track in ("photon", "yellow", "photon_yellow") else "pulsar_green"
    csv_path = os.path.join(GT_DIR, f"{key}_1m_enu.csv")
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append([float(row["s_m"]), float(row["x_m"]), float(row["y_m"]), float(row["heading_rad"]), float(row["kappa_2d"])])
    arr = np.asarray(rows, dtype=np.float64)
    st_rows = []
    with open(os.path.join(GT_DIR, "station_footprint_enu.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            st_rows.append([float(row["x_m"]), float(row["y_m"])])
    with open(os.path.join(GT_DIR, "stardust_specs.json"), encoding="utf-8") as f:
        specs = json.load(f)
    return key, arr, np.asarray(st_rows, dtype=np.float64), specs


def load_trajectory(path: str) -> np.ndarray:
    """Load 3D positions (N, 3) from .npy, .csv, TUM .txt (8 cols), or KITTI .txt (12 cols)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.load(path)
        if arr.ndim == 3 and arr.shape[1:] in ((4, 4), (3, 4)):
            return arr[:, :3, 3].astype(np.float64)
        if arr.ndim == 2 and arr.shape[1] >= 3:
            return arr[:, :3].astype(np.float64)
        raise ValueError(f"Unsupported .npy trajectory shape: {arr.shape}")

    pts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = [p.strip() for p in (s.split(",") if "," in s else s.split()) if p.strip()]
            try:
                vals = [float(p) for p in parts]
            except ValueError:
                continue  # skip header row
            if len(vals) == 12:  # KITTI 3x4 row-major
                pts.append([vals[3], vals[7], vals[11]])
            elif len(vals) >= 7:  # TUM: timestamp tx ty tz qx qy qz qw (or t x y z ...)
                pts.append([vals[1], vals[2], vals[3]])
            elif len(vals) == 4:  # timestamp x y z
                pts.append([vals[1], vals[2], vals[3]])
            elif len(vals) >= 3:  # x y z
                pts.append([vals[0], vals[1], vals[2]])
    if len(pts) < 5:
        raise ValueError(f"Could not parse enough 3D poses from {path} (found {len(pts)})")
    return np.asarray(pts, dtype=np.float64)


def project_to_horizontal(xyz: np.ndarray, up_axis: str = "auto"):
    """Return (xy_2d, z_1d, axis_description) projecting 3D trajectory onto its horizontal plane."""
    if up_axis == "z":
        return xyz[:, [0, 1]].copy(), xyz[:, 2].copy(), "fixed +Z up"
    if up_axis == "y":
        return xyz[:, [0, 2]].copy(), -xyz[:, 1].copy(), "fixed -Y up (OpenCV/camera convention)"
    if up_axis == "x":
        return xyz[:, [1, 2]].copy(), xyz[:, 0].copy(), "fixed +X up"

    # Auto PCA: coaster horizontal span (~290m x 190m) >> vertical span (40.5m)
    centered = xyz - xyz.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    e1, e2, e_up = vt[0], vt[1], vt[2]
    # Ensure right-handed basis
    if np.dot(np.cross(e1, e2), e_up) < 0:
        e2 = -e2
    xy = np.column_stack([centered @ e1, centered @ e2])
    z = centered @ e_up
    return xy, z, "auto PCA (smallest-variance vertical axis)"


def sim2_umeyama(src: np.ndarray, dst: np.ndarray):
    """Closed-form 2D similarity transform (s, R, t) minimizing ||s * R @ src + t - dst||^2."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    sc = src - mu_s
    dc = dst - mu_d
    var_s = float(np.mean(np.sum(sc ** 2, axis=1)))
    if var_s < 1e-12:
        return 1.0, np.eye(2), mu_d - mu_s
    cov = (dc.T @ sc) / len(src)
    u, svals, vt = np.linalg.svd(cov)
    d = np.eye(2)
    if np.linalg.det(u @ vt) < 0:
        d[1, 1] = -1.0
    rot = u @ d @ vt
    scale = float(np.sum(svals * np.diag(d)) / var_s)
    scale = max(scale, 1e-6)
    trans = mu_d - scale * (rot @ mu_s)
    return scale, rot, trans


def nearest_points(query: np.ndarray, ref: np.ndarray):
    """Exact pairwise nearest neighbor in 2D (fast in NumPy for ~1-3k points)."""
    # Chunked to keep memory tiny even for 10k+ SLAM frames
    n = len(query)
    idx_out = np.empty(n, dtype=np.int64)
    dist_out = np.empty(n, dtype=np.float64)
    chunk = 512
    for i in range(0, n, chunk):
        q = query[i : i + chunk]
        d2 = np.sum((q[:, None, :] - ref[None, :, :]) ** 2, axis=2)
        bi = np.argmin(d2, axis=1)
        idx_out[i : i + chunk] = bi
        dist_out[i : i + chunk] = np.sqrt(d2[np.arange(len(q)), bi])
    return idx_out, dist_out


def align_sim2_icp(slam_xy: np.ndarray, gt_xy: np.ndarray, trim_frac: float = 0.85, n_starts: int = 24):
    """Multi-start trimmed Sim(2) ICP aligning slam_xy onto gt_xy (handles unknown scale, yaw, chirality)."""
    # Subsample SLAM trajectory for fast multi-start search
    step = max(1, len(slam_xy) // 400)
    sub = slam_xy[::step]

    gt_center = gt_xy.mean(axis=0)
    gt_rad = float(np.sqrt(np.mean(np.sum((gt_xy - gt_center) ** 2, axis=1))))
    sub_center = sub.mean(axis=0)
    sub_rad = float(np.sqrt(np.mean(np.sum((sub - sub_center) ** 2, axis=1))))
    init_scale = gt_rad / max(sub_rad, 1e-9)

    best_cost = float("inf")
    best_params = None

    for mirror in (False, True):
        base = sub.copy()
        if mirror:
            base[:, 0] = -base[:, 0]
        base_c = base - base.mean(axis=0)

        for k in range(n_starts):
            ang = 2.0 * math.pi * k / n_starts
            c, s = math.cos(ang), math.sin(ang)
            rot = np.array([[c, -s], [s, c]])
            cur = init_scale * (base_c @ rot.T) + gt_center

            # 12 coarse ICP iterations
            for _ in range(12):
                nn_idx, nn_d = nearest_points(cur, gt_xy)
                keep = int(max(10, round(len(cur) * trim_frac)))
                inliers = np.argsort(nn_d)[:keep]
                sc, r_upd, t_upd = sim2_umeyama(cur[inliers], gt_xy[nn_idx[inliers]])
                cur = sc * (cur @ r_upd.T) + t_upd

            _, final_d = nearest_points(cur, gt_xy)
            # Symmetric trimmed cost (penalizes degenerate collapse to a single GT point!)
            _, rev_d = nearest_points(gt_xy[::4], cur)
            cost = float(np.median(final_d) + 0.5 * np.mean(np.sort(final_d)[: int(len(final_d) * trim_frac)]) + 0.35 * np.median(rev_d))
            if cost < best_cost:
                best_cost = cost
                # Recover net transform from base -> cur
                sc_net, r_net, t_net = sim2_umeyama(base, cur)
                best_params = (mirror, sc_net, r_net, t_net)

    # Fine refinement on denser subset (up to 1200 pts)
    mirror, sc_net, r_net, t_net = best_params
    full_base = slam_xy.copy()
    if mirror:
        full_base[:, 0] = -full_base[:, 0]
    fine_step = max(1, len(full_base) // 1200)
    cur = sc_net * (full_base[::fine_step] @ r_net.T) + t_net
    for _ in range(25):
        nn_idx, nn_d = nearest_points(cur, gt_xy)
        keep = int(max(10, round(len(cur) * trim_frac)))
        inliers = np.argsort(nn_d)[:keep]
        sc_u, r_u, t_u = sim2_umeyama(cur[inliers], gt_xy[nn_idx[inliers]])
        cur = sc_u * (cur @ r_u.T) + t_u

    sc_final, r_final, t_final = sim2_umeyama(full_base[::fine_step], cur)
    aligned = sc_final * (full_base @ r_final.T) + t_final
    return aligned, {
        "mirrored": mirror,
        "scale_m_per_unit": float(sc_final),
        "rotation_deg": float(math.degrees(math.atan2(r_final[1, 0], r_final[0, 0]))),
        "translation_m": [float(t_final[0]), float(t_final[1])],
    }


def render_overlay(gt_xy, st_xy, aligned_xy, errs_m, metrics, out_path: str):
    W, H = 1600, 1000
    img = np.full((H, W, 3), (20, 22, 28), dtype=np.uint8)
    x0, y0, x1, y1 = 40, 100, 1140, 960
    cv2.rectangle(img, (x0, y0), (x1, y1), (30, 33, 42), -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), (60, 66, 82), 1)

    all_xy = np.vstack([gt_xy, st_xy, aligned_xy])
    xmin, ymin = all_xy.min(axis=0) - 20.0
    xmax, ymax = all_xy.max(axis=0) + 20.0
    sc = min((x1 - x0 - 80) / (xmax - xmin), (y1 - y0 - 80) / (ymax - ymin))
    ox = x0 + (x1 - x0 - (xmax - xmin) * sc) / 2.0
    oy = y0 + (y1 - y0 - (ymax - ymin) * sc) / 2.0

    def proj(x, y):
        return (int(round(ox + (x - xmin) * sc)), int(round(y1 - (oy - y0) - (y - ymin) * sc)))

    # Station & GT track
    st_poly = np.array([proj(x, y) for x, y in st_xy], dtype=np.int32)
    cv2.fillPoly(img, [st_poly], (52, 54, 68))
    cv2.polylines(img, [st_poly], True, (140, 145, 170), 1, cv2.LINE_AA)
    gt_poly = np.array([proj(x, y) for x, y in gt_xy], dtype=np.int32)
    cv2.polylines(img, [gt_poly], True, (110, 120, 138), 5, cv2.LINE_AA)

    # SLAM trajectory colored by 2D error [0..15m]
    norm_e = np.clip(errs_m / 15.0 * 255.0, 0, 255).astype(np.uint8)
    cmap = cv2.applyColorMap(norm_e.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
    for i in range(len(aligned_xy) - 1):
        cv2.line(img, proj(*aligned_xy[i]), proj(*aligned_xy[i + 1]), tuple(int(v) for v in cmap[i]), 2, cv2.LINE_AA)

    cv2.circle(img, proj(*aligned_xy[0]), 7, (80, 255, 120), -1, cv2.LINE_AA)
    cv2.circle(img, proj(*aligned_xy[-1]), 7, (80, 100, 255), -1, cv2.LINE_AA)

    # Metrics sidebar
    sx = 1175
    cv2.rectangle(img, (sx, y0), (1560, y1), (28, 31, 40), -1)
    cv2.rectangle(img, (sx, y0), (1560, y1), (60, 66, 82), 1)
    lines = [
        ("SLAM vs OSM 2D GT Report", (245, 248, 255), 0.68),
        (f"Track: {metrics['track']}", (185, 195, 215), 0.5),
        (f"Poses: {metrics['num_poses']}", (185, 195, 215), 0.5),
        (f"Up Axis: {metrics['up_axis_used']}", (185, 195, 215), 0.45),
        ("", (0, 0, 0), 0.3),
        ("Sim(2) Alignment", (255, 215, 90), 0.58),
        (f"  Scale: {metrics['alignment']['scale_m_per_unit']:.4f} m/unit", (230, 235, 245), 0.5),
        (f"  Yaw:   {metrics['alignment']['rotation_deg']:+.1f} deg (mirror={metrics['alignment']['mirrored']})", (230, 235, 245), 0.48),
        ("", (0, 0, 0), 0.3),
        ("2D Nearest-Track Error", (255, 215, 90), 0.58),
        (f"  RMSE:   {metrics['error_2d_rmse_m']:.2f} m", (230, 235, 245), 0.52),
        (f"  Median: {metrics['error_2d_median_m']:.2f} m", (230, 235, 245), 0.52),
        (f"  P90:    {metrics['error_2d_p90_m']:.2f} m", (230, 235, 245), 0.52),
        (f"  Max:    {metrics['error_2d_max_m']:.2f} m", (230, 235, 245), 0.52),
        (f"  GT Coverage (<10m): {metrics['gt_coverage_10m_pct']:.1f}%", (230, 235, 245), 0.5),
        ("", (0, 0, 0), 0.3),
        ("3D & Loop Sanity Checks", (255, 215, 90), 0.58),
        (f"  3D Len: {metrics['scaled_3d_length_m']:.1f} m  (GT 1524 m)", (230, 235, 245), 0.48),
        (f"  2D Len: {metrics['scaled_2d_length_m']:.1f} m  (OSM {metrics['gt_2d_length_m']:.0f} m)", (230, 235, 245), 0.48),
        (f"  Height: {metrics['scaled_height_span_m']:.1f} m  (GT 40.5 m)", (230, 235, 245), 0.48),
        (f"  Loop Drift 3D: {metrics['loop_drift_3d_m']:.2f} m", (230, 235, 245), 0.5),
        (f"  Loop Drift 2D: {metrics['loop_drift_2d_m']:.2f} m", (230, 235, 245), 0.5),
        ("", (0, 0, 0), 0.4),
        ("Legend:", (185, 195, 215), 0.5),
        ("  Gray thick line = OSM GT Track", (165, 175, 195), 0.46),
        ("  Turbo line = SLAM (0m..15m err)", (165, 175, 195), 0.46),
        ("  Green dot = Start | Red = End", (165, 175, 195), 0.46),
    ]
    yy = y0 + 38
    for text, col, fsc in lines:
        if text:
            cv2.putText(img, text, (sx + 18, yy), cv2.FONT_HERSHEY_SIMPLEX, fsc, col, 1, cv2.LINE_AA)
        yy += int(round(30 * (fsc / 0.5)))

    cv2.putText(img, "Stardust Racers SLAM 2D Overlay Evaluation", (40, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (245, 248, 255), 2, cv2.LINE_AA)
    cv2.imwrite(out_path, img)


def make_synthetic_demo_traj(gt_arr: np.ndarray) -> np.ndarray:
    """Create a realistic drifting monocular SLAM trajectory (arbitrary scale/yaw + drift) to test the evaluator."""
    rng = np.random.default_rng(42)
    xy = gt_arr[:, 1:3].copy()
    s = gt_arr[:, 0]
    # Plausible synthetic 3D elevation profile (0..40.5m)
    z = 20.25 * (1.0 - np.cos(2.0 * math.pi * s / s[-1] * 3.0)) * np.sin(math.pi * s / s[-1]) ** 2
    z = z / max(z.max(), 1e-6) * 40.5
    # Add cumulative SLAM-like drift (~6m over full loop) + local jitter
    drift = np.cumsum(rng.normal(0.0, 0.14, size=(len(xy), 3)), axis=0)
    xyz = np.column_stack([xy, z]) + drift
    # Apply arbitrary unknown monocular scale (0.042) & 3D rotation
    ang = math.radians(127.0)
    rz = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1]])
    return 0.042 * (xyz @ rz.T) + np.array([3.5, -2.1, 1.2])


def main():
    ap = argparse.ArgumentParser(description="Evaluate a 3D SLAM trajectory against Stardust Racers OSM 2D GT.")
    ap.add_argument("--traj", type=str, help="Path to SLAM trajectory (.txt TUM/KITTI, .csv, or .npy)")
    ap.add_argument("--track", type=str, default="photon", choices=["photon", "pulsar"], help="Reference track (POV videos are on photon)")
    ap.add_argument("--up-axis", type=str, default="auto", choices=["auto", "z", "y", "x"], help="Vertical axis in SLAM frame")
    ap.add_argument("--out", type=str, default="", help="Output overlay PNG path")
    ap.add_argument("--demo-synthetic", action="store_true", help="Run self-test with a synthetic drifting trajectory")
    args = ap.parse_args()

    key, gt_arr, st_xy, specs = load_gt_track(args.track)
    gt_xy = gt_arr[:, 1:3]

    if args.demo_synthetic:
        xyz = make_synthetic_demo_traj(gt_arr)
        out_png = args.out or os.path.join(BASE_DIR, "gt", "_demo_eval_overlay.png")
    else:
        if not args.traj:
            ap.error("--traj is required unless --demo-synthetic is set.")
        xyz = load_trajectory(args.traj)
        stem = os.path.splitext(os.path.basename(args.traj))[0]
        out_png = args.out or os.path.join(BASE_DIR, f"{stem}_gt_overlay.png")

    slam_xy, slam_z, up_desc = project_to_horizontal(xyz, args.up_axis)
    aligned_xy, align_info = align_sim2_icp(slam_xy, gt_xy)
    scale = align_info["scale_m_per_unit"]

    _, errs_m = nearest_points(aligned_xy, gt_xy)
    _, rev_errs_m = nearest_points(gt_xy, aligned_xy)

    scaled_xyz = xyz * scale
    len_3d = float(np.sum(np.linalg.norm(np.diff(scaled_xyz, axis=0), axis=1)))
    len_2d = float(np.sum(np.linalg.norm(np.diff(aligned_xy, axis=0), axis=1)))
    h_span = float((slam_z.max() - slam_z.min()) * scale)
    loop_3d = float(np.linalg.norm(scaled_xyz[-1] - scaled_xyz[0]))
    loop_2d = float(np.linalg.norm(aligned_xy[-1] - aligned_xy[0]))

    metrics = {
        "track": key,
        "num_poses": int(len(xyz)),
        "up_axis_used": up_desc,
        "alignment": align_info,
        "error_2d_rmse_m": round(float(np.sqrt(np.mean(errs_m ** 2))), 3),
        "error_2d_median_m": round(float(np.median(errs_m)), 3),
        "error_2d_p90_m": round(float(np.percentile(errs_m, 90)), 3),
        "error_2d_max_m": round(float(np.max(errs_m)), 3),
        "gt_coverage_10m_pct": round(float(np.mean(rev_errs_m < 10.0) * 100.0), 1),
        "scaled_3d_length_m": round(len_3d, 2),
        "official_3d_length_m": specs["track_length_3d_m"],
        "scaled_2d_length_m": round(len_2d, 2),
        "gt_2d_length_m": specs["tracks"][key]["spline_2d_length_m"],
        "scaled_height_span_m": round(h_span, 2),
        "official_max_height_m": specs["max_height_m"],
        "loop_drift_3d_m": round(loop_3d, 3),
        "loop_drift_2d_m": round(loop_2d, 3),
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    render_overlay(gt_xy, st_xy, aligned_xy, errs_m, metrics, out_png)
    print(json.dumps(metrics, indent=2))
    print(f"Saved overlay PNG -> {out_png}")


if __name__ == "__main__":
    main()
