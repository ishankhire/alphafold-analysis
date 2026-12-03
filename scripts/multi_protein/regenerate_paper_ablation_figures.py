#!/usr/bin/env python3
"""Regenerate the paper's ablation figures from a set of ablation CSVs.

The Overleaf ablation images were drawn by thayes's legacy plotting scripts in
``vizfold-main``. This driver copies those scripts into a work directory,
rewrites only their hard-coded input and output paths, runs them unchanged
otherwise, and optionally installs the regenerated images over the existing
Overleaf files with the same names.

Generators (all in ``vizfold-main``):

- ``MAKE_FINAL_LAYER_PLOTS_JOINT_TRI_END_FIX_PATCHED_METADATA_REPAIRED.py``:
  layerwise ``*__{JOINT,ECOD,CAMEO}.png`` and ``structure_module_tm_scores__*``.
- ``MAKE_FINAL_LAYER_SUBTRACT_TRI_END_FIX_PATCHED_5GROUP.py``: ``DELTA_*``.
- ``make_DELTA_LENGTH_DIRECT_FROM_SPLIT_GLOBALS.py``: ``delta_vs_length_joint__*``.
- ``slurm_scripts_ecod/global_scatter_joint/plots_joint/make_grid.py``:
  ``delta_vs_length_grid.png``.
- ``slurm_scripts_cameo/MAKE_FINAL_GLOBAL_PLOTS_JOINT_TRI_END_FIX.py``: ``violin_*``.
- ``MAKE_FINAL_LAYER_CLUSTER_TRI_END_FIX_PATCHED_10FEAT.py`` and
  ``MAKE_FINAL_LAYER_CLUSTER_PLOTS_ARI_TRI_END_FIX_PATCHED_10FEAT.py``
  (z-score normalization): ``switch_rate_*``.

Run on ``delta_files/layerwise_ablation_csvs`` these reproduce the images the
paper references up to font rasterization. ``--install`` replaces only the
ablation images reached from ``--tex`` (default ``main_v6.tex`` and
``supplemental_v6.tex``), never files with ``CAMEO`` in the name (CAMEO scores
are identical in the full-domain release), and fails if one has no regenerated
counterpart. Unreferenced images in the same folders, some drawn from older
table versions, are left alone.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VIZFOLD = PROJECT_ROOT.parent / "vizfold-main"
DEFAULT_INPUT = PROJECT_ROOT / "delta_files/ablation_full_domain_v1"
# Historical split-global backups; make_DELTA_LENGTH_* reads them for lengths only.
DEFAULT_LENGTH_BACKUP = (
    PROJECT_ROOT / "delta_files/layerwise_ablation_csvs/global"
    / "BACKUP_global_split_files_before_master_resplit_20260618_214225"
)
DEFAULT_OVERLEAF = PROJECT_ROOT / "overleaf_mechanistic_analysis_evoformer"
OVERLEAF_DIRS = ("joint_ecod_cameo_images", "analysis-images")
CLUSTER_NORM = "zscore"


def patch(src: Path, dst: Path, replacements: list[tuple[str, str]]) -> None:
    text = src.read_text()
    for pattern, repl in replacements:
        text, n = re.subn(pattern, lambda _m, r=repl: r, text, flags=re.MULTILINE)
        if n == 0:
            raise SystemExit(f"{src.name}: pattern not found: {pattern}")
    dst.write_text(text)


def stage_inputs(input_dir: Path, length_backup: Path, stage: Path) -> tuple[Path, Path]:
    """Lay the CSVs out as the legacy scripts expect: tables flat, globals in global/."""
    layer_dir = stage / "layerwise"
    global_dir = layer_dir / "global"
    global_dir.mkdir(parents=True)
    src_global = input_dir / "global" if (input_dir / "global").is_dir() else input_dir
    for f in sorted(input_dir.glob("*.csv")):
        if not f.name.startswith("global__"):
            (layer_dir / f.name).symlink_to(f.resolve())
    for f in sorted(src_global.glob("global__*.csv")) + [src_global / "MASTER_global_all_experiments.csv"]:
        (global_dir / f.name).symlink_to(f.resolve())
    if length_backup.is_dir():
        (global_dir / length_backup.name).symlink_to(length_backup.resolve())
    return layer_dir, global_dir


def run(script: Path, cwd: Path, *args: str) -> None:
    env = dict(os.environ, MPLBACKEND="Agg")
    log = cwd / "logs" / f"{script.stem}.log"
    with log.open("w") as fh:
        proc = subprocess.run([sys.executable, str(script), *args], cwd=cwd, env=env,
                              stdout=fh, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise SystemExit(f"{script.name} failed (exit {proc.returncode}); see {log}")
    print(f"ran {script.name}")


def generate(vizfold: Path, layer_dir: Path, global_dir: Path, work: Path) -> dict[str, Path]:
    scripts, out = work / "scripts", work / "out"
    for d in (scripts, out, work / "logs"):
        d.mkdir(parents=True, exist_ok=True)
    q = lambda p: f'Path("{p}")'  # noqa: E731

    o = {k: out / k for k in ("layer", "subtract", "length", "violin", "cluster")}
    for d in o.values():
        d.mkdir()

    s = scripts / "layer.py"
    patch(vizfold / "MAKE_FINAL_LAYER_PLOTS_JOINT_TRI_END_FIX_PATCHED_METADATA_REPAIRED.py", s,
          [(r"^INPUT_DIR = .*$", f"INPUT_DIR = {q(layer_dir)}"),
           (r"^OUTPUT_DIR = .*$", f"OUTPUT_DIR = {q(o['layer'])}")])
    run(s, work)

    s = scripts / "subtract.py"
    patch(vizfold / "MAKE_FINAL_LAYER_SUBTRACT_TRI_END_FIX_PATCHED_5GROUP.py", s,
          [(r"^INPUT_DIR = .*$", f"INPUT_DIR = {q(layer_dir)}"),
           (r"^OUTPUT_DIR = .*$", f"OUTPUT_DIR = {q(o['subtract'])}")])
    run(s, work)

    s = scripts / "length.py"
    patch(vizfold / "make_DELTA_LENGTH_DIRECT_FROM_SPLIT_GLOBALS.py", s,
          [(r"^GLOBAL_DIR = .*$", f"GLOBAL_DIR = {q(global_dir)}"),
           (r"^OUTDIR = .*$", f"OUTDIR = {q(o['length'])}")])
    run(s, work)
    length_plots = o["length"] / "plots_joint"

    s = scripts / "grid.py"
    patch(vizfold / "slurm_scripts_ecod/global_scatter_joint/plots_joint/make_grid.py", s,
          [(r"^IMG_DIR = .*$", f'IMG_DIR = "{length_plots}/"'),
           (r"^OUTPUT_FILE = .*$", f'OUTPUT_FILE = "{length_plots / "delta_vs_length_grid.png"}"')])
    run(s, work)

    run(vizfold / "slurm_scripts_cameo/MAKE_FINAL_GLOBAL_PLOTS_JOINT_TRI_END_FIX.py", work,
        "--global-dir", str(global_dir), "--outdir", str(o["violin"]))

    legacy_cluster = "/u/thayes/vizfold/slurm_scripts_cameo/LAYERWISE_CLUSTERING_TRI_END_FIX_PATCHED_FROM_OLD_10FEAT"
    s = scripts / "cluster.py"
    patch(vizfold / "MAKE_FINAL_LAYER_CLUSTER_TRI_END_FIX_PATCHED_10FEAT.py", s,
          [(r"^INPUT_DIR = .*$", f"INPUT_DIR = {q(layer_dir)}"),
           (r"^OUTPUT_DIR = .*$", f"OUTPUT_DIR = {q(o['cluster'])}")])
    run(s, work)
    s = scripts / "cluster_plots.py"
    patch(vizfold / "MAKE_FINAL_LAYER_CLUSTER_PLOTS_ARI_TRI_END_FIX_PATCHED_10FEAT.py", s,
          [(re.escape(legacy_cluster), str(o["cluster"]))])
    run(s, work)

    produced: dict[str, Path] = {}
    sources = [o["layer"], o["subtract"], length_plots, o["violin"],
               o["cluster"] / f"CLUSTER_PLOTS_{CLUSTER_NORM}"]
    for d in sources:
        for p in sorted(d.glob("*.png")):
            if p.name in produced:
                raise SystemExit(f"duplicate output name {p.name}")
            produced[p.name] = p
    return produced


ABLATION_IMAGE = re.compile(r"(ablate_|violin_|delta_vs_length|DELTA_|structure_module_|switch_rate)")


def referenced_images(overleaf: Path, tex_files: list[str]) -> list[str]:
    """Image paths reached from the given .tex files through \\input{...}, comments ignored."""
    seen, images, queue = set(), [], [overleaf / t for t in tex_files]
    while queue:
        tex = queue.pop(0)
        if tex in seen:
            continue
        seen.add(tex)
        text = "\n".join(line.split("%", 1)[0] for line in tex.read_text().splitlines())
        for name in re.findall(r"\\input\{([^}]+)\}", text):
            queue.append(overleaf / (name if name.endswith(".tex") else f"{name}.tex"))
        for path in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
            if path.split("/")[0] in OVERLEAF_DIRS and path not in images:
                images.append(path)
    return images


def install(produced: dict[str, Path], overleaf: Path, tex_files: list[str], dry_run: bool) -> list[str]:
    """Replace the JOINT/ECOD ablation images the paper references; never CAMEO ones."""
    targets = [p for p in referenced_images(overleaf, tex_files)
               if ABLATION_IMAGE.match(Path(p).name) and "CAMEO" not in Path(p).name]
    missing = [p for p in targets if Path(p).name not in produced or not (overleaf / p).is_file()]
    if missing:
        raise SystemExit("no regenerated image or no existing file for: " + ", ".join(missing))
    if not dry_run:
        for p in targets:
            shutil.copyfile(produced[Path(p).name], overleaf / p)
    return targets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", type=Path, required=True, help="Empty or new directory for staged inputs, scripts and outputs.")
    ap.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--vizfold-main", type=Path, default=DEFAULT_VIZFOLD)
    ap.add_argument("--length-backup-dir", type=Path, default=DEFAULT_LENGTH_BACKUP)
    ap.add_argument("--overleaf-dir", type=Path, default=DEFAULT_OVERLEAF)
    ap.add_argument("--install", action="store_true", help="Overwrite the JOINT/ECOD ablation images the paper references.")
    ap.add_argument("--tex", nargs="+", default=["main_v6.tex", "supplemental_v6.tex"],
                    help="Paper entry points, relative to --overleaf-dir, whose figures are replaced.")
    ap.add_argument("--dry-run", action="store_true", help="With --install, list replacements without copying.")
    args = ap.parse_args()

    work = args.work_dir.resolve()
    if work.exists() and any(work.iterdir()):
        raise SystemExit(f"{work} is not empty")
    work.mkdir(parents=True, exist_ok=True)
    layer_dir, global_dir = stage_inputs(args.input_dir.resolve(), args.length_backup_dir, work / "inputs")
    produced = generate(args.vizfold_main.resolve(), layer_dir, global_dir, work)
    print(f"{len(produced)} images under {work / 'out'}")
    if args.install:
        replaced = install(produced, args.overleaf_dir.resolve(), args.tex, args.dry_run)
        verb = "would replace" if args.dry_run else "replaced"
        print(f"{verb} {len(replaced)} Overleaf images")
        for r in replaced:
            print("  " + r)


if __name__ == "__main__":
    main()
