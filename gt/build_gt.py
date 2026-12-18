"""Build local ENU metric 2D ground-truth reference tracks for Stardust Racers from OSM."""
import csv
import json
import math
import os
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT_DIR = os.path.join(BASE_DIR, "gt")

STATION_WAY_ID = 931026572
TRACKS = {
    "photon_yellow": {
        "osm_way_id": 1284569294,
        "display_name": "Photon (Yellow / Right Launch)",
        "color_bgr": (45, 210, 255),
        "color_hex": "#FFD22D",
    },
    "pulsar_green": {
        "osm_way_id": 1284569304,
        "display_name": "Pulsar (Green / Left Launch)",
        "color_bgr": (95, 225, 115),
        "color_hex": "#73E15F",
    },
}

OFFICIAL_SPECS = {
    "ride_name": "Stardust Racers",
    "park": "Universal Epic Universe (Orlando, FL)",
    "manufacturer": "Mack Rides",
    "track_length_3d_m": 1524.0,
    "track_length_3d_ft": 5000.0,
    "max_height_m": 40.5,
    "max_height_ft": 133.0,
    "max_speed_mps": 27.72,
    "max_speed_mph": 62.0,
    "inversions_per_track": 1,
    "notes": (
        "Official 3D CAD splines are proprietary. 2D track centerlines are sourced from "
        "OpenStreetMap (satellite-traced closed loops, ~100 nodes/track, horizontal projection only). "
        "Use for 2D top-down Sim(2) overlay, planar curvature sanity checks, scale verification, "
        "and combined with 3D length (1524 m), height span (40.5 m), and station loop-closure drift."
    ),
}


def make_wgs84_enu(lat0: float, lon0: float):
    a = 6378137.0
    e2 = 0.00669437999014
    lat0_r = math.radians(lat0)
    rn = a / math.sqrt(1.0 - e2 * math.sin(lat0_r) ** 2)
    rm = a * (1.0 - e2) / (1.0 - e2 * math.sin(lat0_r) ** 2) ** 1.5

    def to_enu(lat: float, lon: float):
        x = math.radians(lon - lon0) * rn * math.cos(lat0_r)
        y = math.radians(lat - lat0) * rm
        return x, y

    return to_enu


def rotate_loop_to_launch_start(pts_closed: np.ndarray) -> np.ndarray:
    """Rotate a closed loop (N+1 points, pts[0]==pts[-1]) so index 0 is the start of the main NE launch."""
    pts = pts_closed[:-1]
    n = len(pts)
    next_pts = np.roll(pts, -1, axis=0)
    vecs = next_pts - pts
    lens = np.linalg.norm(vecs, axis=1)
    # Main Launch 1 is the longest segment (>100m) heading NE (dx>0, dy>0)
    candidates = [i for i in range(n) if lens[i] > 80.0 and vecs[i, 0] > 0 and vecs[i, 1] > 0]
    start_idx = max(candidates, key=lambda i: lens[i]) if candidates else 0
    rotated = np.roll(pts, -start_idx, axis=0)
    return np.vstack([rotated, rotated[0:1]])


def subdivide_long_straights(pts_open: np.ndarray, max_seg_m: float = 15.0) -> np.ndarray:
    """Linearly subdivide long straight segments (>max_seg_m) before spline fitting to prevent overshoot."""
    out = []
    n = len(pts_open)
    for i in range(n):
        p0 = pts_open[i]
        p1 = pts_open[(i + 1) % n]
        dist = float(np.linalg.norm(p1 - p0))
        steps = max(1, int(math.ceil(dist / max_seg_m)))
        for k in range(steps):
            t = k / steps
            out.append((1.0 - t) * p0 + t * p1)
    return np.asarray(out, dtype=np.float64)


def centripetal_catmull_rom_closed(pts_open: np.ndarray, samples_per_seg: int = 20, alpha: float = 0.5) -> np.ndarray:
    """Periodic centripetal Catmull-Rom interpolation (alpha=0.5 prevents cusps and overshoot)."""
    n = len(pts_open)
    dense = []
    for i in range(n):
        p0 = pts_open[(i - 1) % n]
        p1 = pts_open[i]
        p2 = pts_open[(i + 1) % n]
        p3 = pts_open[(i + 2) % n]

        def tj(ti, pa, pb):
            d = float(np.linalg.norm(pb - pa))
            return ti + max(d, 1e-6) ** alpha

        t0 = 0.0
        t1 = tj(t0, p0, p1)
        t2 = tj(t1, p1, p2)
        t3 = tj(t2, p2, p3)

        ts = np.linspace(t1, t2, samples_per_seg, endpoint=False)
        for t in ts:
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            c = (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2
            dense.append(c)
    return np.asarray(dense, dtype=np.float64)


def resample_uniform_closed(dense_open: np.ndarray, step_m: float = 1.0):
    """Resample a closed 2D curve at uniform arc-length spacing and compute heading & signed 2D curvature."""
    closed = np.vstack([dense_open, dense_open[0:1]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    s_cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(s_cum[-1])

    n_samples = max(10, int(round(total_len / step_m)))
    s_unif = np.linspace(0.0, total_len, n_samples, endpoint=False)
    ds = total_len / n_samples

    x_u = np.interp(s_unif, s_cum, closed[:, 0])
    y_u = np.interp(s_unif, s_cum, closed[:, 1])

    # Smooth periodic derivatives (central differences over +/-2m window to suppress OSM vertex jitter)
    win = max(1, int(round(2.0 / ds)))
    dx = (np.roll(x_u, -win) - np.roll(x_u, win)) / (2.0 * win * ds)
    dy = (np.roll(y_u, -win) - np.roll(y_u, win)) / (2.0 * win * ds)
    ddx = (np.roll(x_u, -win) - 2.0 * x_u + np.roll(x_u, win)) / ((win * ds) ** 2)
    ddy = (np.roll(y_u, -win) - 2.0 * y_u + np.roll(y_u, win)) / ((win * ds) ** 2)

    heading = np.arctan2(dy, dx)
    denom = np.maximum((dx ** 2 + dy ** 2) ** 1.5, 1e-9)
    kappa = (dx * ddy - dy * ddx) / denom  # signed 2D curvature [1/m]

    return {
        "s_m": s_unif,
        "x_m": x_u,
        "y_m": y_u,
        "heading_rad": heading,
        "kappa_2d": kappa,
        "total_2d_len_m": total_len,
        "ds_m": ds,
    }


def save_csv(path: str, headers, cols):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for row in zip(*cols):
            w.writerow([f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in row])


def render_gt_figure(st_xy, tracks_data, out_path: str):
    """Render a clean 2-panel GT reference figure (Top-down ENU map + 2D curvature analysis)."""
    W, H = 2000, 1100
    img = np.full((H, W, 3), (20, 22, 28), dtype=np.uint8)

    # Panel 1: Left (x: 40..1240, y: 90..1030) - Top-down ENU map
    # Panel 2: Right (x: 1290..1950) - Top: Curvature heatmap map, Bottom: kappa(s) chart
    p1_x0, p1_y0, p1_x1, p1_y1 = 40, 95, 1230, 1030
    cv2.rectangle(img, (p1_x0, p1_y0), (p1_x1, p1_y1), (30, 33, 42), -1)
    cv2.rectangle(img, (p1_x0, p1_y0), (p1_x1, p1_y1), (60, 66, 82), 1)

    all_xy = np.vstack([st_xy] + [np.column_stack([d["x_m"], d["y_m"]]) for d in tracks_data.values()])
    xmin, ymin = all_xy.min(axis=0) - 22.0
    xmax, ymax = all_xy.max(axis=0) + 22.0

    def make_projector(x0, y0, x1, y1, pad=35):
        sc = min((x1 - x0 - 2 * pad) / (xmax - xmin), (y1 - y0 - 2 * pad) / (ymax - ymin))
        cx = x0 + (x1 - x0 - (xmax - xmin) * sc) / 2.0
        cy = y0 + (y1 - y0 - (ymax - ymin) * sc) / 2.0

        def proj(x, y):
            u = int(round(cx + (x - xmin) * sc))
            v = int(round(y1 - (cy - y0) - (y - ymin) * sc))
            return (u, v)

        return proj, sc

    proj1, sc1 = make_projector(p1_x0, p1_y0, p1_x1, p1_y1, pad=45)

    # 50m ENU Grid
    gx_start = int(math.floor(xmin / 50.0)) * 50
    gx_end = int(math.ceil(xmax / 50.0)) * 50
    gy_start = int(math.floor(ymin / 50.0)) * 50
    gy_end = int(math.ceil(ymax / 50.0)) * 50
    for gx in range(gx_start, gx_end + 1, 50):
        a_pt = proj1(gx, ymin)
        b_pt = proj1(gx, ymax)
        if p1_x0 < a_pt[0] < p1_x1:
            col = (52, 57, 72) if gx == 0 else (38, 42, 54)
            cv2.line(img, (a_pt[0], p1_y0 + 1), (a_pt[0], p1_y1 - 1), col, 1)
            cv2.putText(img, f"{gx}m", (a_pt[0] - 16, p1_y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (125, 132, 150), 1, cv2.LINE_AA)
    for gy in range(gy_start, gy_end + 1, 50):
        a_pt = proj1(xmin, gy)
        if p1_y0 < a_pt[1] < p1_y1:
            col = (52, 57, 72) if gy == 0 else (38, 42, 54)
            cv2.line(img, (p1_x0 + 1, a_pt[1]), (p1_x1 - 1, a_pt[1]), col, 1)
            if a_pt[1] > p1_y0 + 110:
                cv2.putText(img, f"{gy}m", (p1_x0 + 8, a_pt[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (125, 132, 150), 1, cv2.LINE_AA)

    # Station footprint
    st_poly = np.array([proj1(x, y) for x, y in st_xy], dtype=np.int32)
    cv2.fillPoly(img, [st_poly], (52, 54, 68))
    cv2.polylines(img, [st_poly], True, (155, 160, 185), 2, cv2.LINE_AA)
    st_c = proj1(-18.0, 26.0)
    cv2.putText(img, "STATION", (st_c[0] - 46, st_c[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 215, 235), 1, cv2.LINE_AA)

    # Draw both tracks
    for key in ["pulsar_green", "photon_yellow"]:
        d = tracks_data[key]
        col = TRACKS[key]["color_bgr"]
        pts = np.array([proj1(x, y) for x, y in zip(d["x_m"], d["y_m"])], dtype=np.int32)
        cv2.polylines(img, [pts], True, col, 3, cv2.LINE_AA)

    # Launch arrow & distance ticks along Photon (every 200m)
    ph = tracks_data["photon_yellow"]
    p_s0 = proj1(ph["x_m"][0], ph["y_m"][0])
    p_s40 = proj1(ph["x_m"][40], ph["y_m"][40])
    cv2.arrowedLine(img, p_s0, p_s40, (255, 255, 255), 3, cv2.LINE_AA, tipLength=0.28)
    cv2.circle(img, p_s0, 7, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.putText(img, "s=0m (Launch 1)", (p_s0[0] + 10, p_s0[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 255), 1, cv2.LINE_AA)

    for s_mark in [200, 400, 600, 800, 1000, 1200]:
        idx = int(np.argmin(np.abs(ph["s_m"] - s_mark)))
        pm = proj1(ph["x_m"][idx], ph["y_m"][idx])
        cv2.circle(img, pm, 5, (30, 30, 30), -1, cv2.LINE_AA)
        cv2.circle(img, pm, 4, (45, 210, 255), -1, cv2.LINE_AA)
        cv2.putText(img, f"{s_mark}m", (pm[0] + 7, pm[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 225, 175), 1, cv2.LINE_AA)

    # Scale bar (50m) in Panel 1 bottom-right
    sb_len = int(round(50.0 * sc1))
    sb_x1, sb_y = p1_x1 - 35, p1_y1 - 38
    cv2.line(img, (sb_x1 - sb_len, sb_y), (sb_x1, sb_y), (235, 235, 245), 3)
    cv2.line(img, (sb_x1 - sb_len, sb_y - 6), (sb_x1 - sb_len, sb_y + 6), (235, 235, 245), 2)
    cv2.line(img, (sb_x1, sb_y - 6), (sb_x1, sb_y + 6), (235, 235, 245), 2)
    cv2.putText(img, "50 m (ENU East-North)", (sb_x1 - sb_len, sb_y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 225, 235), 1, cv2.LINE_AA)

    # Legend in Panel 1 top-left
    lx, ly = p1_x0 + 22, p1_y0 + 34
    cv2.line(img, (lx, ly), (lx + 30, ly), TRACKS["photon_yellow"]["color_bgr"], 4, cv2.LINE_AA)
    cv2.putText(
        img,
        f"Photon (Yellow, OSM 1284569294) - 2D: {tracks_data['photon_yellow']['total_2d_len_m']:.1f} m  [POV video track]",
        (lx + 40, ly + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.53,
        (240, 240, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.line(img, (lx, ly + 28), (lx + 30, ly + 28), TRACKS["pulsar_green"]["color_bgr"], 4, cv2.LINE_AA)
    cv2.putText(
        img,
        f"Pulsar (Green,  OSM 1284569304) - 2D: {tracks_data['pulsar_green']['total_2d_len_m']:.1f} m",
        (lx + 40, ly + 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.53,
        (240, 240, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        "Official 3D Spec: Length 1,524 m (5,000 ft) | Max Height 40.5 m (133 ft) | Max Speed 99.8 km/h (62 mph)",
        (lx, ly + 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (165, 175, 195),
        1,
        cv2.LINE_AA,
    )

    # Panel 2A (Top Right): Curvature heatmap on Photon track
    p2_x0, p2_y0, p2_x1, p2_y1 = 1270, 95, 1960, 560
    cv2.rectangle(img, (p2_x0, p2_y0), (p2_x1, p2_y1), (30, 33, 42), -1)
    cv2.rectangle(img, (p2_x0, p2_y0), (p2_x1, p2_y1), (60, 66, 82), 1)
    proj2, _ = make_projector(p2_x0, p2_y0, p2_x1, p2_y1, pad=30)

    k_abs = np.abs(ph["kappa_2d"])
    k_max_vis = 0.08  # 1/m (R = 12.5m)
    norm_k = np.clip(k_abs / k_max_vis * 255.0, 0, 255).astype(np.uint8)
    cmap = cv2.applyColorMap(norm_k.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)

    n_ph = len(ph["x_m"])
    for i in range(n_ph):
        j = (i + 1) % n_ph
        pt_a = proj2(ph["x_m"][i], ph["y_m"][i])
        pt_b = proj2(ph["x_m"][j], ph["y_m"][j])
        c = tuple(int(v) for v in cmap[i])
        cv2.line(img, pt_a, pt_b, c, 3, cv2.LINE_AA)

    cv2.putText(img, "Photon 2D Curvature |kappa_2D| [1/m]", (p2_x0 + 16, p2_y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 240, 250), 1, cv2.LINE_AA)
    # Colorbar
    cb_x0, cb_y0, cb_w, cb_h = p2_x1 - 220, p2_y1 - 36, 190, 14
    grad = np.linspace(0, 255, cb_w, dtype=np.uint8).reshape(1, -1)
    grad_bgr = cv2.applyColorMap(grad, cv2.COLORMAP_TURBO)
    img[cb_y0 : cb_y0 + cb_h, cb_x0 : cb_x0 + cb_w] = grad_bgr
    cv2.rectangle(img, (cb_x0, cb_y0), (cb_x0 + cb_w, cb_y0 + cb_h), (180, 185, 200), 1)
    cv2.putText(img, "0.00", (cb_x0, cb_y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (190, 195, 210), 1, cv2.LINE_AA)
    cv2.putText(img, f"{k_max_vis:.2f} (R=12.5m)", (cb_x0 + 92, cb_y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (190, 195, 210), 1, cv2.LINE_AA)

    # Panel 2B (Bottom Right): Signed 2D curvature vs arc length s
    p3_x0, p3_y0, p3_x1, p3_y1 = 1270, 595, 1960, 1030
    cv2.rectangle(img, (p3_x0, p3_y0), (p3_x1, p3_y1), (30, 33, 42), -1)
    cv2.rectangle(img, (p3_x0, p3_y0), (p3_x1, p3_y1), (60, 66, 82), 1)
    cv2.putText(img, "Signed 2D Curvature kappa_2D(s) [1/m] vs 2D Arc Length", (p3_x0 + 16, p3_y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (235, 240, 250), 1, cv2.LINE_AA)

    gx0, gy0, gx1, gy1 = p3_x0 + 62, p3_y0 + 55, p3_x1 - 24, p3_y1 - 45
    cv2.rectangle(img, (gx0, gy0), (gx1, gy1), (24, 26, 34), -1)
    k_lim = 0.12
    s_max = max(d["total_2d_len_m"] for d in tracks_data.values())
    y_zero = int(round((gy0 + gy1) / 2.0))
    cv2.line(img, (gx0, y_zero), (gx1, y_zero), (85, 92, 110), 1)

    for kv in [-0.10, -0.05, 0.0, 0.05, 0.10]:
        yy = int(round(gy1 - (kv + k_lim) / (2 * k_lim) * (gy1 - gy0)))
        cv2.line(img, (gx0, yy), (gx1, yy), (45, 50, 62), 1)
        cv2.putText(img, f"{kv:+.2f}", (gx0 - 52, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 158, 175), 1, cv2.LINE_AA)
    for sv in range(0, int(s_max) + 1, 200):
        xx = int(round(gx0 + (sv / s_max) * (gx1 - gx0)))
        cv2.line(img, (xx, gy0), (xx, gy1), (45, 50, 62), 1)
        cv2.putText(img, f"{sv}m", (xx - 14, gy1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 158, 175), 1, cv2.LINE_AA)

    for key in ["pulsar_green", "photon_yellow"]:
        d = tracks_data[key]
        col = TRACKS[key]["color_bgr"]
        pts = []
        for s_val, k_val in zip(d["s_m"], d["kappa_2d"]):
            xx = int(round(gx0 + (s_val / s_max) * (gx1 - gx0)))
            yy = int(round(gy1 - (np.clip(k_val, -k_lim, k_lim) + k_lim) / (2 * k_lim) * (gy1 - gy0)))
            pts.append((xx, yy))
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, col, 2, cv2.LINE_AA)

    # Title bar
    cv2.putText(
        img,
        "Stardust Racers (Universal Epic Universe) - 2D Reference Track & Curvature (OSM WGS84 -> Local ENU)",
        (40, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.92,
        (245, 247, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        "Origin (0, 0) = Station Centroid | +X = East [m], +Y = North [m] | Uniform 1m Centripetal Catmull-Rom Spline",
        (40, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (160, 170, 190),
        1,
        cv2.LINE_AA,
    )

    cv2.imwrite(out_path, img)


def main():
    raw_path = os.path.join(GT_DIR, "osm_raw_bbox.json")
    with open(raw_path, encoding="utf-8") as f:
        data = json.load(f)

    nodes = {e["id"]: e for e in data["elements"] if e["type"] == "node"}
    ways = {e["id"]: e for e in data["elements"] if e["type"] == "way"}

    st_latlon = [(nodes[nid]["lat"], nodes[nid]["lon"]) for nid in ways[STATION_WAY_ID]["nodes"][:-1]]
    lat0 = float(np.mean([p[0] for p in st_latlon]))
    lon0 = float(np.mean([p[1] for p in st_latlon]))
    to_enu = make_wgs84_enu(lat0, lon0)
    st_xy = np.array([to_enu(lat, lon) for lat, lon in st_latlon], dtype=np.float64)

    save_csv(
        os.path.join(GT_DIR, "station_footprint_enu.csv"),
        ["x_m", "y_m", "lat", "lon"],
        [st_xy[:, 0], st_xy[:, 1], [p[0] for p in st_latlon], [p[1] for p in st_latlon]],
    )

    geojson_features = [
        {
            "type": "Feature",
            "properties": {"name": "Stardust Racers Station", "osm_way_id": STATION_WAY_ID},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[lon, lat] for lat, lon in st_latlon + [st_latlon[0]]]],
            },
        }
    ]

    tracks_data = {}
    track_summaries = {}

    for key, meta in TRACKS.items():
        wid = meta["osm_way_id"]
        latlon = [(nodes[nid]["lat"], nodes[nid]["lon"]) for nid in ways[wid]["nodes"]]
        raw_enu = np.array([to_enu(lat, lon) for lat, lon in latlon], dtype=np.float64)
        rot_enu = rotate_loop_to_launch_start(raw_enu)

        raw_diffs = np.linalg.norm(np.diff(rot_enu, axis=0), axis=1)
        raw_s = np.concatenate([[0.0], np.cumsum(raw_diffs)])
        save_csv(
            os.path.join(GT_DIR, f"{key}_raw_enu.csv"),
            ["s_m", "x_m", "y_m"],
            [raw_s, rot_enu[:, 0], rot_enu[:, 1]],
        )

        # Overshoot-free dense spline + 1m uniform resampling
        sub_open = subdivide_long_straights(rot_enu[:-1], max_seg_m=15.0)
        dense_open = centripetal_catmull_rom_closed(sub_open, samples_per_seg=16, alpha=0.5)
        unif = resample_uniform_closed(dense_open, step_m=1.0)
        tracks_data[key] = unif

        save_csv(
            os.path.join(GT_DIR, f"{key}_1m_enu.csv"),
            ["s_m", "x_m", "y_m", "heading_rad", "kappa_2d"],
            [unif["s_m"], unif["x_m"], unif["y_m"], unif["heading_rad"], unif["kappa_2d"]],
        )

        geojson_features.append(
            {
                "type": "Feature",
                "properties": {
                    "name": meta["display_name"],
                    "track_key": key,
                    "osm_way_id": wid,
                    "stroke": meta["color_hex"],
                    "length_2d_m": round(unif["total_2d_len_m"], 2),
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[lon, lat] for lat, lon in latlon],
                },
            }
        )

        track_summaries[key] = {
            "display_name": meta["display_name"],
            "osm_way_id": wid,
            "raw_nodes": len(rot_enu) - 1,
            "raw_2d_length_m": round(float(raw_s[-1]), 2),
            "spline_2d_length_m": round(float(unif["total_2d_len_m"]), 2),
            "uniform_samples": int(len(unif["s_m"])),
            "max_abs_kappa_2d_inv_m": round(float(np.max(np.abs(unif["kappa_2d"]))), 4),
            "min_radius_2d_m": round(float(1.0 / max(np.max(np.abs(unif["kappa_2d"])), 1e-6)), 2),
        }

    with open(os.path.join(GT_DIR, "stardust_racers.geojson"), "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": geojson_features}, f, indent=2)

    specs = dict(OFFICIAL_SPECS)
    specs["enu_origin"] = {"lat": lat0, "lon": lon0, "reference": "Stardust Racers station centroid"}
    specs["tracks"] = track_summaries
    with open(os.path.join(GT_DIR, "stardust_specs.json"), "w", encoding="utf-8") as f:
        json.dump(specs, f, indent=2)

    fig_path = os.path.join(GT_DIR, "stardust_racers_topdown_gt.png")
    render_gt_figure(st_xy, tracks_data, fig_path)

    print(json.dumps(track_summaries, indent=2))
    print(f"Saved GT visualization -> {fig_path}")


if __name__ == "__main__":
    main()
