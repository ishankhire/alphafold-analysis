"""Freeze the ECOD cohort, prediction manifests and experimental references."""
import argparse
from collections import Counter
from itertools import permutations
from pathlib import Path, PurePosixPath
import random
import shutil
import tarfile

from random_layer_ablation_common import (
    ALIGNMENT_FILES, CANONICAL_ABLATIONS, CATEGORIES, COMPONENTS, DRAWS, ECOD, FASTA_ROOT, LAYERS,
    MAIN, MASK_FIELDS, REPLAY, SKIP_COUNTS, SMOKE, TRIANGLE, digest, has_content,
    comparison_protocol, historical_curves, parent_chains, read_csv, seed_for, write_csv, write_json,
)

COHORT_SEED = 20261201
# Discontinuous ECOD domains whose FASTA fuses the segments, plus one suspected
# case (docs/analysis/suspicious_proteins.md). Production swaps any sampled one
# for a seeded draw of similar length from the same class; the frozen smoke and
# replay manifests keep the original sample.
FLAGGED = frozenset((
    "000000464", "000002735", "000004796", "000007068", "000008710", "000008876",
    "000009122", "001291870", "001349406", "001843702", "001312438",
))
REPLACEMENT_LENGTH = (300, 440)  # Up to the chunking threshold in the worker


def population(args):
    eligible = {
        row["protein_id"] for row in read_csv(args.eligibility)
        if row["source"] == "ecod" and row["eligibility_status"] == "eligible"
    }
    categories = {row["prot"].zfill(9): row for row in read_csv(args.categories)}
    counts = Counter(categories[pid]["category"] for pid in eligible)
    if counts != CATEGORIES:
        raise ValueError(f"Unexpected eligible ECOD category counts: {counts}")
    return eligible, categories


def protein_record(pid, categories, args):
    fasta = args.fasta_root / f"{pid}.fasta"
    alignments = args.alignment_root / pid
    old_baseline = args.archived_experiments / pid / f"{pid}_baseline_global_layers_0_to_47_run1"
    old_baseline = old_baseline / "predictions" / f"{pid}_model_1_ptm_unrelaxed.pdb"
    return {
        "protein_id": pid, "category": categories[pid]["category"],
        "length": int(categories[pid]["length"]), "cohort_seed": COHORT_SEED,
        "fasta_path": str(fasta.resolve()), "alignment_path": str(alignments.resolve()),
        "archived_baseline_pdb": str(old_baseline.resolve()),
    }


def cohort(args):
    eligible, categories = population(args)
    result = {}
    rng = random.Random(COHORT_SEED)
    for category in CATEGORIES:
        candidates = sorted(pid for pid in eligible if categories[pid]["category"] == category)
        for pid in rng.sample(candidates, 8):
            result[pid] = protein_record(pid, categories, args)
    return result


def replace_flagged(proteins, args):
    """Swap flagged domains without disturbing the rest of the seeded sample."""
    eligible, categories = population(args)
    curves = historical_curves(args.historical, list(COMPONENTS))
    low, high = REPLACEMENT_LENGTH
    replacements = {}
    for pid in sorted(set(proteins) & FLAGGED):
        category = proteins.pop(pid)["category"]
        pool = sorted(
            candidate for candidate in eligible
            if categories[candidate]["category"] == category and candidate not in FLAGGED
            and candidate not in proteins and low <= int(categories[candidate]["length"]) <= high
            and all((candidate, component, direction) in curves
                    for component in COMPONENTS for direction in ("fwd", "rev"))
        )
        if not pool:
            raise ValueError(f"No replacement candidates for {pid}")
        new = random.Random(seed_for("ecod-ablation-v1-replacement", pid)).choice(pool)
        proteins[new] = protein_record(new, categories, args)
        replacements[pid] = new
    return replacements


def task(pid, component, condition, draw, layers, mask_seed=""):
    count = len(layers)
    run_id = f"{pid}__{component or 'baseline'}__{condition}__k{count:02d}"
    if draw:
        run_id += f"__d{draw}"
    return dict(zip(MASK_FIELDS, (
        run_id, pid, component, condition, draw, count, " ".join(map(str, sorted(layers))),
        mask_seed, seed_for("ecod-ablation-v1-data", pid),
    )))


def main_tasks(proteins):
    for pid in sorted(proteins):
        yield task(pid, "", "unablated", "", [])
        for component in COMPONENTS:
            for draw in range(1, DRAWS + 1):
                seed = seed_for("ecod-ablation-v1-mask", pid, component, draw)
                order = random.Random(seed).sample(range(LAYERS), LAYERS)
                for count in SKIP_COUNTS:
                    yield task(pid, component, "random", draw, order[:count], seed)


def replay_proteins(proteins, curves):
    ordered = sorted(proteins, key=lambda pid: (proteins[pid]["length"], pid))
    ranks = {pid: rank for rank, pid in enumerate(ordered)}
    targets = (0, (len(ordered) - 1) / 2, len(ordered) - 1)
    candidates = []
    for pid in ordered:
        baseline = Path(proteins[pid]["archived_baseline_pdb"])
        if not baseline.is_file() or any((pid, TRIANGLE, d) not in curves for d in ("fwd", "rev")):
            continue
        try:
            parent_chains(baseline)
        except ValueError:
            continue
        candidates.append(pid)
    if len(candidates) < 3:
        raise ValueError("Replay needs three domains with historical curves and template headers")

    def rank(group):
        return (-len({proteins[pid]["category"] for pid in group}),
                sum(abs(ranks[pid] - target) for pid, target in zip(group, targets)), group)

    return min((group for group in permutations(candidates, 3)
                if ranks[group[0]] < ranks[group[1]] < ranks[group[2]]), key=rank)


def replay_tasks(proteins):
    for pid in proteins:
        yield task(pid, "", "unablated", "", [])
        for count in range(1, LAYERS):
            yield task(pid, TRIANGLE, "fwd", "", range(count))
            yield task(pid, TRIANGLE, "rev", "", range(LAYERS - count, LAYERS))
        yield task(pid, TRIANGLE, "both", "", range(LAYERS))


def smoke_tasks(proteins):
    ordered = sorted(proteins, key=lambda pid: (proteins[pid]["length"], pid))
    selected = {ordered[round(i * (len(ordered) - 1) / 4)] for i in range(5)}
    component_by_protein = dict(zip(sorted(selected), COMPONENTS))
    return [row for row in main_tasks(selected)
            if row["component"] == component_by_protein[row["protein_id"]]
            and row["draw"] == 1 and row["skip_count"] == 2]


def stage_references(proteins, archive, root):
    expected = {f"{pid}.pdbnum.pdb" for pid in proteins}
    root.mkdir(parents=True, exist_ok=True)
    found = set()
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = PurePosixPath(member.name).name
            if name not in expected:
                continue
            if not member.isfile() or not member.size or name in found:
                raise ValueError(f"Invalid or duplicate ECOD reference: {member.name}")
            output = root / name
            with tar.extractfile(member) as source:
                data = source.read()
            if output.exists() and output.read_bytes() != data:
                raise ValueError(f"Existing reference differs from the archive: {output}")
            if not output.exists():
                temporary = output.with_suffix(".staging")
                with temporary.open("wb") as stream:
                    stream.write(data)
                temporary.replace(output)
            found.add(name)
    if found != expected:
        raise ValueError(f"ECOD archive missing {sorted(expected - found)}")


def prepare(args):
    protocol = comparison_protocol(args.historical) if args.phase != "smoke" else None
    proteins = cohort(args)
    extra = {}
    if args.phase == "main":
        extra = {"replacements": replace_flagged(proteins, args), "flagged": sorted(FLAGGED),
                 "replacement_length": list(REPLACEMENT_LENGTH)}
        runs = list(main_tasks(proteins))
    elif args.phase == "replay":
        trio = replay_proteins(proteins, historical_curves(args.historical, [TRIANGLE]))
        runs = list(replay_tasks(trio))
    else:
        runs = smoke_tasks(proteins)
    root = args.root or {"main": MAIN, "replay": REPLAY, "smoke": SMOKE}[args.phase]
    selected = sorted({row["protein_id"] for row in runs})
    references = args.references.resolve() if args.references else (root / "references").resolve()
    for pid in selected:
        protein = proteins[pid]
        missing = [path for path in (Path(protein["fasta_path"]),
                   *(Path(protein["alignment_path"]) / pid / name for name in ALIGNMENT_FILES))
                   if not has_content(path)]
        if missing:
            raise ValueError(f"Missing input files for {pid}: {missing}")
        fasta_lines = Path(protein["fasta_path"]).read_text().splitlines()
        headers = [line[1:].split("|", 1)[0].split()[0] for line in fasta_lines
                   if line.startswith(">")]
        if headers != [pid]:
            raise ValueError(f"Unexpected FASTA targets for {pid}: {headers}")
        protein["sequence_length"] = sum(len(line.strip()) for line in fasta_lines
                                         if not line.startswith(">"))
        if not protein["sequence_length"]:
            raise ValueError(f"Empty FASTA sequence for {pid}")
        protein["reference_path"] = str(references / f"{pid}.pdbnum.pdb")
    if args.references is None:
        stage_references(selected, args.reference_archive, references)
    if missing := [pid for pid in selected if not has_content(Path(proteins[pid]["reference_path"]))]:
        raise ValueError(f"Missing experimental PDBs: {missing}")

    metadata = root / "metadata"
    write_csv(metadata / "cohort.csv", list(proteins[selected[0]]),
              (proteins[pid] for pid in selected), freeze=True)
    write_csv(metadata / "layer_masks.csv", MASK_FIELDS, runs, freeze=True)
    write_json(metadata / "run_manifest.json", {
        "phase": args.phase, "cohort_seed": COHORT_SEED, "cohort_population": CATEGORIES,
        "eligible_sha256": digest(args.eligibility), "categories_sha256": digest(args.categories),
        "n_domains": len(selected), "n_predictions": len(runs),
        "historical": str(args.historical.resolve()),
        "comparison_protocol": protocol,
        "mask_sha256": digest(metadata / "layer_masks.csv"), "skip_counts": list(SKIP_COUNTS),
        **extra,
    }, freeze=True)
    print(f"{root}: {len(selected)} domains, {len(runs)} predictions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "replay", "main"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--eligibility", type=Path, required=True)
    parser.add_argument("--categories", type=Path, required=True)
    parser.add_argument("--fasta-root", type=Path, default=FASTA_ROOT)
    parser.add_argument("--alignment-root", type=Path, default=ECOD / "alignments")
    parser.add_argument("--archived-experiments", type=Path, default=ECOD / "experiments")
    parser.add_argument("--historical", type=Path, default=CANONICAL_ABLATIONS)
    parser.add_argument("--reference-archive", type=Path, default=ECOD / "pdbs/ecod.latest.pdb.tar.gz")
    parser.add_argument("--references", type=Path, help="Existing flat experimental PDB directory")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
