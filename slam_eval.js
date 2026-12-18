/**
 * Pure client-side 3D SLAM trajectory parser & Sim(2) Trimmed Umeyama ICP evaluator.
 * Zero external dependencies — runs 100% locally in the browser (GitHub Pages compatible).
 */
(function (global) {
  "use strict";

  /** Parse NumPy .npy binary buffer (float32 / float64, (N,3), (N,3,4), or (N,4,4)). */
  function parseNpy(arrayBuffer) {
    const bytes = new Uint8Array(arrayBuffer);
    if (bytes[0] !== 0x93 || String.fromCharCode(...bytes.slice(1, 6)) !== "NUMPY") {
      throw new Error("Invalid .npy magic header");
    }
    const major = bytes[6];
    const dv = new DataView(arrayBuffer);
    let headerLen, offset;
    if (major === 1) {
      headerLen = dv.getUint16(8, true);
      offset = 10 + headerLen;
    } else {
      headerLen = dv.getUint32(8, true);
      offset = 12 + headerLen;
    }
    const header = new TextDecoder("ascii").decode(bytes.slice(offset - headerLen, offset));
    const descrM = header.match(/'descr'\s*:\s*'([^']+)'/);
    const shapeM = header.match(/'shape'\s*:\s*\(([^)]+)\)/);
    if (!descrM || !shapeM) throw new Error("Could not parse .npy header metadata");
    const descr = descrM[1];
    const dims = shapeM[1].split(",").map((s) => s.trim()).filter(Boolean).map(Number);

    let data;
    if (descr.endsWith("f8")) {
      data = new Float64Array(arrayBuffer, offset);
    } else if (descr.endsWith("f4")) {
      data = new Float32Array(arrayBuffer, offset);
    } else {
      throw new Error(`Unsupported .npy dtype: ${descr} (use float32 or float64)`);
    }

    const pts = [];
    if (dims.length === 2 && dims[1] >= 3) {
      const n = dims[0], c = dims[1];
      for (let i = 0; i < n; i++) {
        pts.push([data[i * c], data[i * c + 1], data[i * c + 2]]);
      }
    } else if (dims.length === 3 && (dims[1] === 4 || dims[1] === 3) && dims[2] === 4) {
      const n = dims[0], stride = dims[1] * 4;
      for (let i = 0; i < n; i++) {
        const b = i * stride;
        pts.push([data[b + 3], data[b + 7], data[b + 11]]);
      }
    } else {
      throw new Error(`Unsupported .npy shape: (${dims.join(", ")})`);
    }
    if (pts.length < 5) throw new Error("Trajectory has fewer than 5 poses");
    return pts;
  }

  /** Parse text trajectories: TUM (8 cols), KITTI (12 cols), or CSV/TXT (3-4 cols). */
  function parseTextTrajectory(text) {
    const pts = [];
    const lines = text.split(/\r?\n/);
    for (const raw of lines) {
      const s = raw.trim();
      if (!s || s.startsWith("#")) continue;
      const parts = (s.includes(",") ? s.split(",") : s.split(/\s+/)).map((p) => p.trim()).filter(Boolean);
      const vals = parts.map(Number);
      if (vals.some((v) => !Number.isFinite(v))) continue;
      if (vals.length === 12) {
        pts.push([vals[3], vals[7], vals[11]]);
      } else if (vals.length >= 7 || vals.length === 4) {
        pts.push([vals[1], vals[2], vals[3]]);
      } else if (vals.length >= 3) {
        pts.push([vals[0], vals[1], vals[2]]);
      }
    }
    if (pts.length < 5) throw new Error(`Could not parse enough 3D poses (found ${pts.length})`);
    return pts;
  }

  /** 3x3 symmetric matrix Jacobi eigendecomposition -> sorted descending eigenvalues & eigenvectors. */
  function eigenSym3x3(A) {
    const M = [
      [A[0][0], A[0][1], A[0][2]],
      [A[1][0], A[1][1], A[1][2]],
      [A[2][0], A[2][1], A[2][2]],
    ];
    const V = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ];
    for (let iter = 0; iter < 30; iter++) {
      let p = 0, q = 1, maxOff = Math.abs(M[0][1]);
      if (Math.abs(M[0][2]) > maxOff) { p = 0; q = 2; maxOff = Math.abs(M[0][2]); }
      if (Math.abs(M[1][2]) > maxOff) { p = 1; q = 2; maxOff = Math.abs(M[1][2]); }
      if (maxOff < 1e-12) break;
      const diff = M[q][q] - M[p][p];
      const t = Math.abs(M[p][q]) < 1e-30 ? 0 : (Math.sign(diff || 1) / (Math.abs(diff) / (2 * M[p][q]) + Math.hypot(diff / (2 * M[p][q]), 1)));
      const c = 1 / Math.hypot(1, t);
      const s = t * c;
      const tau = s / (1 + c);
      const h = t * M[p][q];
      M[p][p] -= h;
      M[q][q] += h;
      M[p][q] = M[q][p] = 0;
      for (let r = 0; r < 3; r++) {
        if (r !== p && r !== q) {
          const g = M[r][p], hr = M[r][q];
          M[r][p] = M[p][r] = g - s * (hr + g * tau);
          M[r][q] = M[q][r] = hr + s * (g - hr * tau);
        }
        const vp = V[r][p], vq = V[r][q];
        V[r][p] = vp - s * (vq + vp * tau);
        V[r][q] = vq + s * (vp - vq * tau);
      }
    }
    const pairs = [0, 1, 2].map((i) => ({ val: M[i][i], vec: [V[0][i], V[1][i], V[2][i]] }));
    pairs.sort((a, b) => b.val - a.val);
    return pairs;
  }

  function projectToHorizontal(xyz, upAxis) {
    if (upAxis === "z") {
      return {
        xy: xyz.map((p) => [p[0], p[1]]),
        z: xyz.map((p) => p[2]),
        desc: "fixed +Z up",
      };
    }
    if (upAxis === "y") {
      return {
        xy: xyz.map((p) => [p[0], p[2]]),
        z: xyz.map((p) => -p[1]),
        desc: "fixed -Y up (OpenCV/camera convention)",
      };
    }
    if (upAxis === "x") {
      return {
        xy: xyz.map((p) => [p[1], p[2]]),
        z: xyz.map((p) => p[0]),
        desc: "fixed +X up",
      };
    }
    // Auto PCA: smallest-variance axis is vertical (40.5m vs 290m x 190m footprint)
    const n = xyz.length;
    let mx = 0, my = 0, mz = 0;
    for (const p of xyz) { mx += p[0]; my += p[1]; mz += p[2]; }
    mx /= n; my /= n; mz /= n;
    const cov = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (const p of xyz) {
      const dx = p[0] - mx, dy = p[1] - my, dz = p[2] - mz;
      cov[0][0] += dx * dx; cov[0][1] += dx * dy; cov[0][2] += dx * dz;
      cov[1][1] += dy * dy; cov[1][2] += dy * dz; cov[2][2] += dz * dz;
    }
    cov[1][0] = cov[0][1]; cov[2][0] = cov[0][2]; cov[2][1] = cov[1][2];
    const eig = eigenSym3x3(cov);
    const e1 = eig[0].vec, e2 = eig[1].vec.slice(), eUp = eig[2].vec;
    // Right-handed check: (e1 x e2) . eUp >= 0
    const cx = e1[1] * e2[2] - e1[2] * e2[1];
    const cy = e1[2] * e2[0] - e1[0] * e2[2];
    const cz = e1[0] * e2[1] - e1[1] * e2[0];
    if (cx * eUp[0] + cy * eUp[1] + cz * eUp[2] < 0) {
      e2[0] = -e2[0]; e2[1] = -e2[1]; e2[2] = -e2[2];
    }
    const xy = new Array(n);
    const z = new Array(n);
    for (let i = 0; i < n; i++) {
      const dx = xyz[i][0] - mx, dy = xyz[i][1] - my, dz = xyz[i][2] - mz;
      xy[i] = [dx * e1[0] + dy * e1[1] + dz * e1[2], dx * e2[0] + dy * e2[1] + dz * e2[2]];
      z[i] = dx * eUp[0] + dy * eUp[1] + dz * eUp[2];
    }
    return { xy, z, desc: "auto PCA (smallest-variance vertical axis)" };
  }

  /** Closed-form 2D Umeyama Sim(2): minimize sum ||s * R(theta) * src_i + t - dst_i||^2 (proper rotation, det(R)=+1). */
  function sim2Umeyama(src, dst, indices) {
    const m = indices ? indices.length : src.length;
    let msx = 0, msy = 0, mdx = 0, mdy = 0;
    for (let k = 0; k < m; k++) {
      const i = indices ? indices[k] : k;
      msx += src[i][0]; msy += src[i][1];
      mdx += dst[i][0]; mdy += dst[i][1];
    }
    msx /= m; msy /= m; mdx /= m; mdy /= m;
    let varS = 0, a = 0, b = 0;
    // For proper 2D rotation R(theta) = [[c,-s],[s,c]]:
    // sum dst_c^T R src_c = c * sum(sx*dx + sy*dy) + s * sum(sx*dy - sy*dx) = c*a + s*b
    for (let k = 0; k < m; k++) {
      const i = indices ? indices[k] : k;
      const sx = src[i][0] - msx, sy = src[i][1] - msy;
      const dx = dst[i][0] - mdx, dy = dst[i][1] - mdy;
      varS += sx * sx + sy * sy;
      a += sx * dx + sy * dy;
      b += sx * dy - sy * dx;
    }
    if (varS < 1e-12) return { s: 1, c: 1, sn: 0, tx: mdx - msx, ty: mdy - msy };
    const norm = Math.hypot(a, b);
    const c = norm > 1e-12 ? a / norm : 1;
    const sn = norm > 1e-12 ? b / norm : 0;
    const s = Math.max(norm / varS, 1e-6);
    const tx = mdx - s * (c * msx - sn * msy);
    const ty = mdy - s * (sn * msx + c * msy);
    return { s, c, sn, tx, ty };
  }

  function applySim2(pts, tf) {
    const { s, c, sn, tx, ty } = tf;
    const out = new Array(pts.length);
    for (let i = 0; i < pts.length; i++) {
      const x = pts[i][0], y = pts[i][1];
      out[i] = [s * (c * x - sn * y) + tx, s * (sn * x + c * y) + ty];
    }
    return out;
  }

  function nearestPoints(query, ref) {
    const n = query.length, rlen = ref.length;
    const idx = new Int32Array(n);
    const dist = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const qx = query[i][0], qy = query[i][1];
      let bestJ = 0, bestD2 = Infinity;
      for (let j = 0; j < rlen; j++) {
        const dx = qx - ref[j][0], dy = qy - ref[j][1];
        const d2 = dx * dx + dy * dy;
        if (d2 < bestD2) { bestD2 = d2; bestJ = j; }
      }
      idx[i] = bestJ;
      dist[i] = Math.sqrt(bestD2);
    }
    return { idx, dist };
  }

  function quantile(arr, q) {
    const sorted = Array.from(arr).sort((a, b) => a - b);
    const pos = Math.min(sorted.length - 1, Math.max(0, Math.floor(q * (sorted.length - 1))));
    return sorted[pos];
  }

  function alignSim2ICP(slamXY, gtXY, trimFrac = 0.85, nStarts = 24) {
    const stride = Math.max(1, Math.floor(slamXY.length / 320));
    const sub = [];
    for (let i = 0; i < slamXY.length; i += stride) sub.push(slamXY[i]);

    const gtSub = [];
    for (let i = 0; i < gtXY.length; i += 4) gtSub.push(gtXY[i]);

    let gcx = 0, gcy = 0;
    for (const p of gtXY) { gcx += p[0]; gcy += p[1]; }
    gcx /= gtXY.length; gcy /= gtXY.length;
    let gtVar = 0;
    for (const p of gtXY) gtVar += (p[0] - gcx) ** 2 + (p[1] - gcy) ** 2;
    const gtRad = Math.sqrt(gtVar / gtXY.length);

    let scx = 0, scy = 0;
    for (const p of sub) { scx += p[0]; scy += p[1]; }
    scx /= sub.length; scy /= sub.length;
    let subVar = 0;
    for (const p of sub) subVar += (p[0] - scx) ** 2 + (p[1] - scy) ** 2;
    const initScale = gtRad / Math.max(Math.sqrt(subVar / sub.length), 1e-9);

    let bestCost = Infinity;
    let best = null;
    const keepSub = Math.max(10, Math.round(sub.length * trimFrac));

    for (const mirror of [false, true]) {
      const base = sub.map((p) => [mirror ? -p[0] : p[0], p[1]]);
      let bcx = 0, bcy = 0;
      for (const p of base) { bcx += p[0]; bcy += p[1]; }
      bcx /= base.length; bcy /= base.length;
      const baseC = base.map((p) => [p[0] - bcx, p[1] - bcy]);

      for (let k = 0; k < nStarts; k++) {
        const ang = (2 * Math.PI * k) / nStarts;
        const c = Math.cos(ang), sn = Math.sin(ang);
        let cur = applySim2(baseC, { s: initScale, c, sn, tx: gcx, ty: gcy });

        for (let it = 0; it < 10; it++) {
          const nn = nearestPoints(cur, gtXY);
          const order = Array.from({ length: cur.length }, (_, i) => i).sort((a, b) => nn.dist[a] - nn.dist[b]);
          const inliers = order.slice(0, keepSub);
          const dstMatched = new Array(cur.length);
          for (const i of inliers) dstMatched[i] = gtXY[nn.idx[i]];
          const upd = sim2Umeyama(cur, dstMatched, inliers);
          cur = applySim2(cur, upd);
        }

        const fnn = nearestPoints(cur, gtXY);
        const rnn = nearestPoints(gtSub, cur);
        const fSorted = Array.from(fnn.dist).sort((a, b) => a - b);
        let trimMean = 0;
        for (let i = 0; i < keepSub; i++) trimMean += fSorted[i];
        trimMean /= keepSub;
        const cost = fSorted[Math.floor(fSorted.length / 2)] + 0.5 * trimMean + 0.35 * quantile(rnn.dist, 0.5);
        if (cost < bestCost) {
          bestCost = cost;
          best = { mirror, tf: sim2Umeyama(base, cur, null) };
        }
      }
    }

    // Fine refinement
    const fullBase = slamXY.map((p) => [best.mirror ? -p[0] : p[0], p[1]]);
    const fStride = Math.max(1, Math.floor(fullBase.length / 900));
    const fineBase = [];
    for (let i = 0; i < fullBase.length; i += fStride) fineBase.push(fullBase[i]);
    let cur = applySim2(fineBase, best.tf);
    const keepFine = Math.max(10, Math.round(cur.length * trimFrac));

    for (let it = 0; it < 22; it++) {
      const nn = nearestPoints(cur, gtXY);
      const order = Array.from({ length: cur.length }, (_, i) => i).sort((a, b) => nn.dist[a] - nn.dist[b]);
      const inliers = order.slice(0, keepFine);
      const dstMatched = new Array(cur.length);
      for (const i of inliers) dstMatched[i] = gtXY[nn.idx[i]];
      const upd = sim2Umeyama(cur, dstMatched, inliers);
      cur = applySim2(cur, upd);
    }

    const finalTf = sim2Umeyama(fineBase, cur, null);
    const aligned = applySim2(fullBase, finalTf);
    return {
      aligned,
      info: {
        mirrored: best.mirror,
        scale_m_per_unit: finalTf.s,
        rotation_deg: (Math.atan2(finalTf.sn, finalTf.c) * 180) / Math.PI,
        translation_m: [finalTf.tx, finalTf.ty],
      },
    };
  }

  /** Deterministic PRNG (Mulberry32) for reproducible synthetic drifting SLAM demo. */
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function makeSyntheticDemoTraj(gtPts) {
    const rand = mulberry32(42);
    const randn = () => {
      const u1 = Math.max(1e-9, rand()), u2 = rand();
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    };
    const sMax = gtPts[gtPts.length - 1].s || 1280;
    const rawZ = gtPts.map((p) => {
      const u = p.s / sMax;
      return (1 - Math.cos(2 * Math.PI * u * 3)) * Math.sin(Math.PI * u) ** 2;
    });
    const maxZ = Math.max(...rawZ, 1e-6);
    let dx = 0, dy = 0, dz = 0;
    const ang = (127 * Math.PI) / 180;
    const ca = Math.cos(ang), sa = Math.sin(ang);
    return gtPts.map((p, i) => {
      dx += randn() * 0.13;
      dy += randn() * 0.13;
      dz += randn() * 0.10;
      const x = p.x + dx;
      const y = p.y + dy;
      const z = (rawZ[i] / maxZ) * 40.5 + dz;
      return [0.042 * (ca * x - sa * y) + 3.5, 0.042 * (sa * x + ca * y) - 2.1, 0.042 * z + 1.2];
    });
  }

  function evaluateTrajectory(xyz, gtPts, specs, trackKey, upAxis = "auto") {
    const gtXY = gtPts.map((p) => [p.x, p.y]);
    const proj = projectToHorizontal(xyz, upAxis);
    const { aligned, info } = alignSim2ICP(proj.xy, gtXY);
    const scale = info.scale_m_per_unit;

    const fwd = nearestPoints(aligned, gtXY).dist;
    const rev = nearestPoints(gtXY, aligned).dist;

    let sumSq = 0, maxErr = 0;
    for (let i = 0; i < fwd.length; i++) {
      sumSq += fwd[i] * fwd[i];
      if (fwd[i] > maxErr) maxErr = fwd[i];
    }
    let covCnt = 0;
    for (let i = 0; i < rev.length; i++) if (rev[i] < 10.0) covCnt++;

    let len3d = 0, len2d = 0;
    for (let i = 1; i < xyz.length; i++) {
      len3d += Math.hypot(
        (xyz[i][0] - xyz[i - 1][0]) * scale,
        (xyz[i][1] - xyz[i - 1][1]) * scale,
        (xyz[i][2] - xyz[i - 1][2]) * scale
      );
      len2d += Math.hypot(aligned[i][0] - aligned[i - 1][0], aligned[i][1] - aligned[i - 1][1]);
    }
    let zMin = Infinity, zMax = -Infinity;
    for (const v of proj.z) { if (v < zMin) zMin = v; if (v > zMax) zMax = v; }
    const hSpan = (zMax - zMin) * scale;
    const n = xyz.length;
    const loop3d = Math.hypot(
      (xyz[n - 1][0] - xyz[0][0]) * scale,
      (xyz[n - 1][1] - xyz[0][1]) * scale,
      (xyz[n - 1][2] - xyz[0][2]) * scale
    );
    const loop2d = Math.hypot(aligned[n - 1][0] - aligned[0][0], aligned[n - 1][1] - aligned[0][1]);

    const visStride = Math.max(1, Math.floor(aligned.length / 3000));
    const visPts = [];
    for (let i = 0; i < aligned.length; i += visStride) {
      visPts.push([aligned[i][0], aligned[i][1], fwd[i]]);
    }
    if ((aligned.length - 1) % visStride !== 0) {
      visPts.push([aligned[n - 1][0], aligned[n - 1][1], fwd[n - 1]]);
    }

    return {
      metrics: {
        track: trackKey,
        num_poses: n,
        up_axis_used: proj.desc,
        alignment: info,
        error_2d_rmse_m: Math.sqrt(sumSq / fwd.length),
        error_2d_median_m: quantile(fwd, 0.5),
        error_2d_p90_m: quantile(fwd, 0.9),
        error_2d_max_m: maxErr,
        gt_coverage_10m_pct: (covCnt / rev.length) * 100,
        scaled_3d_length_m: len3d,
        official_3d_length_m: specs.track_length_3d_m,
        scaled_2d_length_m: len2d,
        gt_2d_length_m: specs.tracks[trackKey].spline_2d_length_m,
        scaled_height_span_m: hSpan,
        official_max_height_m: specs.max_height_m,
        loop_drift_3d_m: loop3d,
        loop_drift_2d_m: loop2d,
      },
      aligned_xy_err: visPts,
    };
  }

  global.CoasterSlamEval = {
    parseNpy,
    parseTextTrajectory,
    makeSyntheticDemoTraj,
    evaluateTrajectory,
  };
})(window);
