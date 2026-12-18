# Stardust Racers — Roller Coaster SLAM & 2D Track GT Benchmark Inspector

Interactive web viewer, OpenStreetMap-derived local ENU 2D reference tracks, and Sim(2) ICP trajectory evaluation toolkit for benchmarking **SOTA Visual / Monocular SLAM** (e.g., MASt3R-SLAM, DROID-SLAM, DPVO, ViPE, MegaSaM, ORB-SLAM3) on high-speed, high-rotation roller coaster POV footage (**Stardust Racers** at Universal Epic Universe, Mack Rides).

- **Live Web App (GitHub Pages):** https://gisbi-kim.github.io/stardust-racers-slam-benchmark/
- **Google Earth 3D View:** [Universal Epic Universe — Stardust Racers](https://earth.google.com/web/search/Universal+Epic+Universe,+%ec%97%90%ed%94%bd+%eb%8c%80%eb%a1%9c+%ec%98%ac%eb%9e%9c%eb%8f%84+%ed%94%8c%eb%a1%9c%eb%a6%ac%eb%8b%a4+%eb%af%b8%ea%b5%ad/@28.44096374,-81.44561374,35.44966271a,617.41532167d,35y,-163.46138509h,74.86751092t,0r/data=CiwiJgokCREYuYXDs0BAERMYuYXDs0DAGdbVvBRWS0xAIYaR9eyOuUzAQgIIAUICCAA)
- **OpenStreetMap Source Ways:**
  - Photon (Yellow / POV track): https://www.openstreetmap.org/way/1284569294
  - Pulsar (Green track): https://www.openstreetmap.org/way/1284569304
  - Station footprint: https://www.openstreetmap.org/way/931026572

![Stardust Racers 2D ENU Reference Track & Curvature](./gt/stardust_racers_topdown_gt.png)

## Why Roller Coaster POV for SLAM?
Stardust Racers is a demanding real-world stress test for monocular/visual SLAM:
- **Extreme dynamics:** Dual LSM launches up to `99.8 km/h` (`27.72 m/s`), `40.5 m` elevation span, `1,524 m` 3D track length, and an inverted *Celestial Spin* roll.
- **Dueling dynamic distractors:** Two independent trains (*Photon* Yellow & *Pulsar* Green) launch simultaneously and crisscross mid-air — testing robustness against fast moving foreground objects.
- **Exact closed-loop topology:** Every run starts and ends in the same station (`Loop Closure = 0 m`), providing a strict self-consistency metric even without 3D CAD GT.

## Features (100% Static Web App + Python CLI)
- **Interactive 2D ENU Metric Map:** Zoom/pan, hover ENU `(x, y)` / heading / signed 2D curvature `κ_2D` / radius `R`, curvature heatmap mode, and direct OSM links.
- **Synchronized 2D Curvature Profile `κ_2D(s)`:** Exact formulas for cumulative 2D arc length `s` and signed planar curvature `κ_2D(s) = ±1/R(s)` synced to the map cursor.
- **YouTube Embed + Live `t ↔ s` Keyframe Timeline + Local MP4 Frame Inspector:** Embeds official YouTube POVs (*Front Seat POVs* 4:3 GoPro `7ai4RDs1aac` and *National Coasters* Short `jNxNVWiWbiM`, both riding the **Yellow Photon** track) with visually-inferred timestamp-to-track (`t ↔ s`) keyframe chips & live synchronized map marker via YouTube IFrame API, plus a client-side local MP4 loader for `-1f/+1f` frame-step inspection.
- **Embedded GT Trajectory Downloads (`gt/`):** One-click downloads & inline CSV preview for `photon_yellow_1m_enu.csv`, `pulsar_green_1m_enu.csv`, `pov_7ai4RDs1aac_keyframes.json`, `sample_demo_slam_tum.txt`, `stardust_racers.geojson`, and `eval_slam_2d.py`.
- **In-Browser Sim(2) Trimmed Umeyama ICP Evaluator (`slam_eval.js`):** Drag & drop `TUM (.txt)`, `KITTI (.txt)`, `CSV (x,y,z)`, or `NumPy (.npy)` SLAM trajectories directly in the browser (never uploaded to any server) for instant Sim(2) alignment, 2D error heatmap overlay, 3D length / height / loop-drift sanity checks.

## GT Provenance & Error Budget (For SLAM Researchers)
| Component | Details | Effective Accuracy / Caveat |
|---|---|---|
| **2D Track Centerlines** | Manually digitized on **OpenStreetMap** over **Orange County Orthoimagery** (2025-03-19, ~15 cm/px GSD), 99–102 raw vertices/track | Ground-level sections (station, launch, brake): **±0.5–2 m** |
| **Elevated Sections (`z ≤ 40.5 m`)** | Orthoimagery is orthorectified to ground DTM, not elevated track DSM | Relief displacement $\Delta r = z\tan\theta$ induces **±3–8 m** horizontal shift at top-hats/hills |
| **Spline & Curvature `κ_2D(s)`** | Linear subdivision (`≤15 m`) on straight launches → periodic Centripetal Catmull-Rom (`α=0.5`) → `Δs=1.0 m` uniform sampling | Good for turn polarity (`+` CCW / `-` CW) & location; local peaks reflect ~8 m OSM vertex spacing |
| **3D Official Specs (`stardust_specs.json`)** | Universal / RCDB published **scalar summary only** (3D CAD is proprietary/unreleased) | 3D arc length `1,524.0 m`, max height `40.5 m`, max speed `27.72 m/s`, exact station loop closure (`0 m`) |

## Python CLI Evaluation
```bash
python eval_slam_2d.py --traj path/to/slam_tum.txt --track photon --up-axis auto
# Or run the built-in synthetic drifting SLAM self-test:
python eval_slam_2d.py --demo-synthetic
```

## Credits & Licensing
- **Map Data:** © OpenStreetMap contributors (ODbL).
- **Embedded POV Videos:** Played directly via official YouTube embeds — credit to **Front Seat POVs / CoasterDash** (`7ai4RDs1aac`) and **National Coasters / Jesiah Olson** (`jNxNVWiWbiM`). No video files are redistributed in this repository.
