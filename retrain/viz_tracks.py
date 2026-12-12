"""Track feasibility check for retrain v2 (viz_tracks v2, 2026-12-11).

Question: with the measured steering limit (sim-v2, about 17 deg), which corners can the car
physically not drive?  R_min = wheelbase / tan(steering_limit) = 0.28 / tan(0.29) = 0.94 m.

Two checks on the center lane raceline (raceline1_<dir>.csv, the line the v1 expert followed):
  1. Line radius: red where R < R_min, orange where R < 1.2 R_min. This is pessimistic, because
     a short curvature peak at a hairpin apex can be driven by going slightly wide.
  2. Best case drive: a kinematic car with |curvature| <= 1/R_min follows the line with pure pursuit
     (lookahead 0.4, 0.7, 1.0 m, speed does not matter). Car edge to wall distance is read from the
     map. A corner is "physically impossible" only if every lookahead hits the wall there
     (inference: one controller family, not a proof).
(v1 of this script also tried a minimum curvature line with trajectory_planning_helpers.opt_min_curv;
its radii came out smaller than the center line, so it was dropped as unreliable.)

Output (generated, do not commit): retrain/track_feasibility/<variant>.png, summary.json
Usage: .venv/bin/python retrain/viz_tracks.py [--workers 8]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")  # v1 ran 8 workers x all cores and was very slow
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import yaml

from f1tenth_sim.utils import load_simulator_config

TRACKS_DIR = ROOT / "f1tenth_sim" / "f1tenth_racetracks"
MANIFEST_PATH = TRACKS_DIR / "retrain_tracks_manifest.json"
OUT_DIR = ROOT / "retrain" / "track_feasibility"
MARGIN = 1.2
LOOKAHEADS = (0.4, 0.7, 1.0)
WARN_CLEARANCE = 0.05  # car edge closer than this to a wall: orange in the drive check


def limits():
    sim = load_simulator_config()
    r_min = (sim.dynamics.lf + sim.dynamics.lr) / np.tan(sim.vehicle.steering_limit)
    return float(r_min), float(MARGIN * r_min), sim.vehicle.width / 2.0


def stretches(mask):
    """Contiguous True stretches of a 1D mask: list of (start, end) index pairs."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


class WallMap:
    """Distance to the nearest wall pixel (m), from the map image."""

    def __init__(self, variant):
        import cv2

        map_dir = TRACKS_DIR / variant
        with (map_dir / f"{variant}_map.yaml").open(encoding="utf-8") as stream:
            map_yaml = yaml.safe_load(stream)
        self.image = cv2.imread(str(map_dir / f"{variant}_map.png"), cv2.IMREAD_GRAYSCALE)
        self.res, self.origin = map_yaml["resolution"], map_yaml["origin"]
        self.dist = cv2.distanceTransform((self.image > 127).astype(np.uint8), cv2.DIST_L2, 5) * self.res
        h, w = self.image.shape
        self.extent = [self.origin[0], self.origin[0] + w * self.res, self.origin[1], self.origin[1] + h * self.res]

    def __call__(self, xy):
        h, w = self.image.shape
        cols = np.clip(((xy[:, 0] - self.origin[0]) / self.res).astype(int), 0, w - 1)
        rows = np.clip((h - (xy[:, 1] - self.origin[1]) / self.res).astype(int), 0, h - 1)
        return self.dist[rows, cols]


def best_case_drive(line, r_min, walls, half_width, ds=0.02):
    """Kinematic pure pursuit with limited curvature. Returns (best path, best clearance per line point).

    Clearance = car edge to wall (m). For each line point the best (largest) of the lookaheads is kept.
    """
    from scipy.spatial import cKDTree

    n = len(line)
    tree = cKDTree(line)
    length = float(np.linalg.norm(np.diff(np.vstack((line, line[:1])), axis=0), axis=1).sum())
    best = np.full(n, -np.inf)
    best_path, best_score = None, -np.inf
    for lookahead in LOOKAHEADS:
        p = line[0].astype(float).copy()
        heading = np.arctan2(line[1, 1] - line[0, 1], line[1, 0] - line[0, 0])
        pts = np.empty((int(1.15 * length / ds), 2))
        for k in range(len(pts)):
            _, idx = tree.query(p)
            j = idx
            while np.hypot(*(line[j % n] - p)) < lookahead and j < idx + n:
                j += 1
            target = line[j % n]
            alpha = np.arctan2(target[1] - p[1], target[0] - p[0]) - heading
            alpha = (alpha + np.pi) % (2 * np.pi) - np.pi
            heading += np.clip(2.0 * np.sin(alpha) / lookahead, -1.0 / r_min, 1.0 / r_min) * ds
            p = p + ds * np.array([np.cos(heading), np.sin(heading)])
            pts[k] = p
        clearance = walls(pts) - half_width
        _, near = tree.query(pts)
        per_point = np.full(n, np.inf)
        np.minimum.at(per_point, near, clearance)  # worst clearance near each line point in this run
        per_point[np.isinf(per_point)] = np.nan
        best = np.fmax(best, per_point)
        score = np.nanmin(per_point)
        if score > best_score:
            best_path, best_score = pts, score
    return best_path, best


def colored(axis, xy, colors, width, style="-"):
    from matplotlib.collections import LineCollection

    segments = np.stack((xy[:-1], xy[1:]), axis=1)
    axis.add_collection(LineCollection(segments, colors=colors[:-1], linewidths=width, linestyles=style))


def analyze(variant, info, r_min, r_margin, half_width):
    import matplotlib.pyplot as plt

    walls = WallMap(variant)
    result = {"variant": variant, "track": info["track"], "width_m": info["target_width_m"], "directions": {}}
    fig, axes = plt.subplots(2, 4, figsize=(20, 10), gridspec_kw={"width_ratios": [2, 1, 1, 1]})
    for row, direction in enumerate(("cw", "ccw")):
        entry = info["directions"].get(direction, {})
        d = {"error": entry.get("error")}
        result["directions"][direction] = d
        path = TRACKS_DIR / variant / f"raceline1_{direction}.csv"
        for axis in axes[row]:
            axis.imshow(walls.image, cmap="gray", extent=walls.extent, vmin=0, vmax=255)
            axis.set_xticks([]), axis.set_yticks([]), axis.set_aspect("equal")
        if not path.exists():
            axes[row, 0].set_title(f"{direction}: no center line ({d['error']})", fontsize=10)
            continue
        v = np.loadtxt(path, delimiter=";", skiprows=1, ndmin=2)[:-1]  # drop the closing duplicate point
        xy, radius = v[:, 1:3], 1.0 / np.maximum(np.abs(v[:, 4]), 1e-9)
        drive, clearance = best_case_drive(xy, r_min, walls, half_width)

        line_colors = np.where(radius < r_min, "#d62728", np.where(radius < r_margin, "#ff9f1c", "#2ca02c"))
        tight = stretches(radius < r_min)
        line_clear = walls(xy) - half_width
        all_hits = stretches(clearance < 0.0)
        # a hit where the line itself already nearly touches a wall is a track generation problem, not steering
        # steering is the cause if the line itself is fine there, or the drive is clearly worse than the line
        def line_ok(ab):
            line_min = np.min(line_clear[max(ab[0] - 25, 0):ab[1] + 26])
            drive_min = np.nanmin(clearance[ab[0]:ab[1] + 1])
            return line_min >= WARN_CLEARANCE or drive_min < line_min - 0.05
        hits = [ab for ab in all_hits if line_ok(ab)]
        line_wall = [ab for ab in all_hits if not line_ok(ab)]
        close = stretches(clearance < WARN_CLEARANCE)
        d.update({
            "length_m": round(float(v[-1, 0]), 1),
            "line_min_radius_m": round(float(radius.min()), 3),
            "line_tight_corners": len(tight),
            "drive_min_clearance_m": round(float(np.nanmin(clearance)), 3),
            "drive_wall_hits": len(hits),
            "drive_close_calls": len(close),
            "line_wall_hits": len(line_wall),
            "line_min_clearance_m": round(float(line_clear.min()), 3),
            "hit_points": [[round(float(c), 1) for c in xy[(a + b) // 2]] for a, b in hits],
        })
        full = axes[row, 0]
        colored(full, np.vstack((xy, xy[:1])), np.append(line_colors, line_colors[0]), 2.0)
        full.plot(drive[:, 0], drive[:, 1], color="#1f3a93", linewidth=0.6)
        for a, b in hits:
            full.plot(*xy[(a + b) // 2], "x", color="red", markersize=14, markeredgewidth=3)
        for a, b in line_wall:
            full.plot(*xy[(a + b) // 2], "o", color="purple", markersize=12, fillstyle="none", markeredgewidth=2)
        pad = 1.5
        full.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad)
        full.set_ylim(xy[:, 1].min() - pad, xy[:, 1].max() + pad)
        full.set_title(f"{variant} {direction}: line Rmin {d['line_min_radius_m']} m, {len(tight)} tight corner(s); "
                       f"steering hits {len(hits)}, line-too-close {len(line_wall)}", fontsize=10)
        # zooms: wall hits first, then tight corners with the least clearance
        spots = [((a + b) // 2, "hits wall") for a, b in hits] + [((a + b) // 2, "line too close to wall") for a, b in line_wall]
        for a, b in sorted(tight, key=lambda ab: np.nanmin(clearance[ab[0]:ab[1] + 1])):
            mid = (a + b) // 2
            if all(abs(mid - s) > 40 for s, _ in spots):
                spots.append((mid, f"min clearance {np.nanmin(clearance[max(a - 25, 0):b + 25]):.2f} m"))
        for k, axis in enumerate(axes[row, 1:]):
            if k >= len(spots):
                axis.set_visible(False)
                continue
            mid, label = spots[k]
            centre = xy[mid]
            colored(axis, np.vstack((xy, xy[:1])), np.append(line_colors, line_colors[0]), 3.0)
            axis.plot(drive[:, 0], drive[:, 1], color="#1f3a93", linewidth=1.5)
            r = 3.0
            axis.set_xlim(centre[0] - r, centre[0] + r)
            axis.set_ylim(centre[1] - r, centre[1] + r)
            axis.set_title(f"R={radius[max(mid - 5, 0):mid + 5].min():.2f} m, {label}", fontsize=10,
                           color="red" if "hits" in label else ("purple" if "line" in label else "black"))
    fig.suptitle(f"line color: red R<{r_min:.2f} m, orange R<{r_margin:.2f} m, green ok.  "
                 f"blue = best case drive with 17 deg steering.  red X = hits the wall even in the best case (steering). purple O = the line itself is too close to a wall.",
                 fontsize=11)
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{variant}.png", dpi=72)
    plt.close(fig)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--variants", nargs="*", default=None)
    args = parser.parse_args()
    r_min, r_margin, half_width = limits()
    settings = yaml.safe_load((ROOT / "config.yaml").read_text())["retrain"]
    manifest = json.loads(MANIFEST_PATH.read_text())["variants"]
    if args.variants:
        manifest = {k: manifest[k] for k in args.variants}
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(analyze, v, info, r_min, r_margin, half_width) for v, info in manifest.items()]
        for future in as_completed(futures):
            r = future.result()
            r["role"] = "eval" if r["track"] in settings["eval_tracks"] else "train"
            results.append(r)
            print(r["variant"], {k: (d.get("line_tight_corners"), d.get("drive_wall_hits"))
                                 for k, d in r["directions"].items()}, flush=True)
    results.sort(key=lambda r: (r["role"], r["variant"]))
    (OUT_DIR / "summary.json").write_text(json.dumps(
        {"r_min_m": r_min, "r_margin_m": r_margin, "lookaheads_m": LOOKAHEADS, "variants": results}, indent=2) + "\n")
    print(f"Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
