"""Local web server for Stardust Racers SLAM & GT Inspector.

Serves the interactive viewer, GT JSON/CSV assets, byte-range MP4 video streaming,
and a POST /api/eval_slam endpoint that runs Sim(2) ICP alignment against OSM GT.
"""
import csv
import http.server
import json
import mimetypes
import os
import re
import socketserver
import tempfile
import urllib.parse

import numpy as np

from eval_slam_2d import (
    align_sim2_icp,
    load_gt_track,
    load_trajectory,
    make_synthetic_demo_traj,
    nearest_points,
    project_to_horizontal,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIEWER_DIR = os.path.join(BASE_DIR, "viewer")
GT_DIR = os.path.join(BASE_DIR, "gt")
VIDEOS_DIR = os.path.join(BASE_DIR, "videos")


def build_gt_payload():
    with open(os.path.join(GT_DIR, "stardust_specs.json"), encoding="utf-8") as f:
        specs = json.load(f)

    station = []
    with open(os.path.join(GT_DIR, "station_footprint_enu.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            station.append([round(float(row["x_m"]), 3), round(float(row["y_m"]), 3)])

    tracks = {}
    for key in ("photon_yellow", "pulsar_green"):
        pts = []
        with open(os.path.join(GT_DIR, f"{key}_1m_enu.csv"), encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pts.append(
                    {
                        "s": round(float(row["s_m"]), 2),
                        "x": round(float(row["x_m"]), 3),
                        "y": round(float(row["y_m"]), 3),
                        "h": round(float(row["heading_rad"]), 4),
                        "k": round(float(row["kappa_2d"]), 5),
                    }
                )
        tracks[key] = pts

    videos = []
    if os.path.isdir(VIDEOS_DIR):
        for fname in sorted(os.listdir(VIDEOS_DIR)):
            if fname.lower().endswith((".mp4", ".webm", ".mov")):
                fpath = os.path.join(VIDEOS_DIR, fname)
                label = (
                    "Front Seat POVs (4:3 GoPro · 1920x1436 · 30fps · Photon)"
                    if "7ai4RDs1aac" in fname
                    else "National Coasters Short (9:16 · 1080x1920 · 30fps · Photon)"
                    if "jNxNVWiWbiM" in fname
                    else fname
                )
                videos.append(
                    {
                        "filename": fname,
                        "label": label,
                        "url": "/videos/" + urllib.parse.quote(fname),
                        "size_mb": round(os.path.getsize(fpath) / (1024 * 1024), 2),
                        "fps": 30.0,
                    }
                )

    return {"specs": specs, "station": station, "tracks": tracks, "videos": videos}


GT_PAYLOAD_BYTES = json.dumps(build_gt_payload()).encode("utf-8")


def run_eval_api(xyz: np.ndarray, track: str = "photon", up_axis: str = "auto"):
    key, gt_arr, _, specs = load_gt_track(track)
    gt_xy = gt_arr[:, 1:3]
    slam_xy, slam_z, up_desc = project_to_horizontal(xyz, up_axis)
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

    # Downsample trajectory for smooth canvas rendering if > 3000 poses
    stride = max(1, len(aligned_xy) // 3000)
    vis_pts = [
        [round(float(aligned_xy[i, 0]), 3), round(float(aligned_xy[i, 1]), 3), round(float(errs_m[i]), 3)]
        for i in range(0, len(aligned_xy), stride)
    ]
    if (len(aligned_xy) - 1) % stride != 0:
        vis_pts.append([round(float(aligned_xy[-1, 0]), 3), round(float(aligned_xy[-1, 1]), 3), round(float(errs_m[-1]), 3)])

    return {
        "metrics": {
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
        },
        "aligned_xy_err": vis_pts,
    }


class CoasterHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, obj_or_bytes, status=200):
        body = obj_or_bytes if isinstance(obj_or_bytes, bytes) else json.dumps(obj_or_bytes).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _serve_file_with_range(self, fpath: str):
        if not os.path.isfile(fpath):
            self.send_error(404, "File not found")
            return
        file_size = os.path.getsize(fpath)
        ctype = mimetypes.guess_type(fpath)[0] or "application/octet-stream"
        if fpath.endswith(".html"):
            ctype = "text/html; charset=utf-8"

        range_hdr = self.headers.get("Range")
        if range_hdr:
            m = re.match(r"bytes=(\d*)-(\d*)", range_hdr)
            if m:
                start = int(m.group(1)) if m.group(1) else 0
                end = int(m.group(2)) if m.group(2) else file_size - 1
                end = min(end, file_size - 1)
                if start > end or start >= file_size:
                    self.send_error(416, "Requested Range Not Satisfiable")
                    return
                length = end - start + 1
                self.send_response(206)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Content-Length", str(length))
                self.end_headers()
                with open(fpath, "rb") as f:
                    f.seek(start)
                    rem = length
                    while rem > 0:
                        chunk = f.read(min(65536, rem))
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                        except (BrokenPipeError, ConnectionResetError):
                            break
                        rem -= len(chunk)
                return

        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(file_size))
        self.end_headers()
        with open(fpath, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    break

    def _safe_join(self, root: str, rel: str):
        rel = urllib.parse.unquote(rel).lstrip("/\\")
        cand = os.path.abspath(os.path.join(root, rel))
        if not cand.startswith(os.path.abspath(root)):
            return None
        return cand

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            return self._serve_file_with_range(os.path.join(BASE_DIR, "index.html"))
        if path == "/slam_eval.js":
            return self._serve_file_with_range(os.path.join(BASE_DIR, "slam_eval.js"))
        if path == "/eval_slam_2d.py":
            return self._serve_file_with_range(os.path.join(BASE_DIR, "eval_slam_2d.py"))
        if path == "/api/gt":
            return self._send_json(GT_PAYLOAD_BYTES)
        if path == "/api/demo_slam":
            qs = urllib.parse.parse_qs(parsed.query)
            track = qs.get("track", ["photon"])[0]
            _, gt_arr, _, _ = load_gt_track(track)
            xyz = make_synthetic_demo_traj(gt_arr)
            return self._send_json(run_eval_api(xyz, track=track, up_axis="auto"))
        if path.startswith("/videos/"):
            fp = self._safe_join(VIDEOS_DIR, path[len("/videos/") :])
            return self._serve_file_with_range(fp) if fp else self.send_error(403)
        if path.startswith("/gt/"):
            fp = self._safe_join(GT_DIR, path[len("/gt/") :])
            return self._serve_file_with_range(fp) if fp else self.send_error(403)
        self.send_error(404)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/eval_slam":
            return self.send_error(404)
        qs = urllib.parse.parse_qs(parsed.query)
        track = qs.get("track", ["photon"])[0]
        up_axis = qs.get("up_axis", ["auto"])[0]
        fname = qs.get("filename", ["traj.txt"])[0]
        ext = os.path.splitext(fname)[1].lower() or ".txt"

        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 50 * 1024 * 1024:
            return self._send_json({"error": "Invalid file size (must be >0 and <=50MB)"}, status=400)
        raw = self.rfile.read(length)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tf:
                tf.write(raw)
                tmp_path = tf.name
            xyz = load_trajectory(tmp_path)
            res = run_eval_api(xyz, track=track, up_axis=up_axis)
            return self._send_json(res)
        except Exception as exc:
            return self._send_json({"error": str(exc)}, status=400)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    port = int(os.environ.get("PORT", "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), CoasterHandler)
    print(f"Stardust Racers SLAM Inspector running at http://localhost:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
