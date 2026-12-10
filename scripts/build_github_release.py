"""Build the GitHub source tree and the four release assets from the frozen run."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "delivery/github-2048"
ABL = "experiments/final_ablation_20261210"
PAIRED = "experiments/paired_20261210"
REACH = "experiments/reach80"
BASE = ".runtime/qwen_base"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
# Upstream Git blob IDs and Git LFS SHA-256, from Qwen/Qwen2.5-0.5B-Instruct
# /api/models/Qwen/Qwen2.5-0.5B-Instruct/tree/<REVISION> on Hugging Face.
QWEN_GIT_BLOBS = {
    "LICENSE": "6634c8cc3133b3848ec74b9f275acaaa1ea618ab",
    "config.json": "0dbb161213629a23f0fc00ef286e6b1e366d180f",
    "generation_config.json": "dfc11073787daf1b0f9c0f1499487ab5f4c93738",
    "merges.txt": "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0",
    "tokenizer.json": "443909a61d429dff23010e5bddd28ff530edda00",
    "tokenizer_config.json": "07bfe0640cb5a0037f9322287fbfc682806cf672",
    "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569",
}
QWEN_WEIGHTS = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"


def under(directory, names):
    return {f"{directory}/{name}" for name in names.split()}


def matching(pattern):
    return {p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern) if p.is_file()
            and "__pycache__" not in p.parts}


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def asset_paths():
    data = under("data", "teacher_d1aug_r0.npz dagger_d1aug_r1.npz dagger_d1aug_r2.npz")
    data |= under(PAIRED, "sft.jsonl dagger.jsonl combined.jsonl student.npz before_boards.npz paired_probe.npz")
    data |= under("experiments/distill_inputs", "dev.npz train.npz simple/dev.npz simple/train.npz")
    data |= under(REACH, "td_demo/train.npz direct_dagger_labels/train.npz td_tc_stable/selfplay.npz td_long/selfplay.npz value_onpolicy/episodes.npz")

    checkpoints = under("results/models", "llm_rl_qwen05b/adapter_model.safetensors reach2048/rows.npy")
    checkpoints |= under("experiments/distill_afterstate", "best.pt")
    checkpoints |= under(".runtime", "row_coefficients.pt")
    for stage in ("sft", "dagger", "rl"):
        checkpoints |= under(f"{PAIRED}/{stage}", "adapter_model.safetensors tokenizer.json")
    checkpoints |= under(REACH, "value/value.pt value/rows.npy value_onpolicy/residual.npy value_onpolicy/rows.npy direct_warmup/best.pt direct_warmup/policy.pt td_tc_stable/best.pt td_long/best.pt td_dev_snapshot_131072.pt td_qwen_mid/qwen.pt")
    # The published historical checksums refer to these exact two ZIPs.
    checkpoints |= under(ABL, "refit_runs/full.pt refit_runs/no_tuples.pt 2048_ablation_results.zip submission_prep/2048_single_move_final.zip")
    return {
        "policy.zip": under("results/models", "distilled_2048/policy.pt reach2048_single/policy.pt"),
        "training-data.zip": data,
        "training-checkpoints.zip": checkpoints,
        "qwen-base.zip": {f"{BASE}/{name}" for name in (*QWEN_GIT_BLOBS, "model.safetensors", "revision.txt")},
    }


def source_paths():
    paths = {"README.md", ".gitattributes", ".gitignore", "requirements.txt", "requirements-llm.txt"}
    for pattern in ("requirements-*.txt", "src/*.py", "src/*.cu", "src/*.cs", "scripts/*.py",
                    "tests/*.py", "docs/**/*.md", "docs/*.txt", "docs/verification*.json",
                    "games/2048/**/*.py", "lunwen/*.tex",
                    "lunwen/*.cls", "lunwen/dase7506_report.pdf", "lunwen/figures/*.tex",
                    "lunwen/figures/ablation2048_final.*", "lunwen/figures/azul_rl_gate.pdf",
                    "results/ablation_figures/*", "results/github_repro_6edd76e/*.json",
                    "results/github_repro_6edd76e/*.md", "results/eval_*.json",
                    "experiments/controls_41000/*.json", "experiments/distill_benchmark/*.json",
                    f"{REACH}/td_*.json", f"{ABL}/*.json", f"{ABL}/*.csv",
                    f"{ABL}/reference_runs/*.json", f"{ABL}/feature_runs/*.json", f"{ABL}/refit_runs/*.json"):
        paths |= matching(pattern)
    paths |= under("games/2048", "README.md requirements.txt")
    paths |= under("results/models", "reach2048_single/LICENSE reach2048_single/model.json distilled_2048/LICENSE reach2048/LICENSE reach2048/policy.json llm_rl_qwen05b/adapter_config.json llm_rl_qwen05b/tokenizer_config.json llm_rl_qwen05b/train_meta.json")
    paths |= under(ABL, "report.md SHA256SUMS.txt submission_prep/build_release.py submission_prep/README.md submission_prep/verification.json submission_prep/verification_cuda.json")
    paths |= under(PAIRED, "before.json after.json paired.json protocol.json rl/reward_groups.jsonl rl/trainer_log.json")
    for stage in ("sft", "dagger", "rl"):
        paths |= under(f"{PAIRED}/{stage}", "adapter_config.json tokenizer_config.json chat_template.jinja train_meta.json")
    paths |= under("experiments/distill_inputs", "meta.json simple/meta.json simple/control_validation.json")
    paths |= under("experiments/distill_afterstate", "training.json dev_games.json")
    paths |= under(REACH, "protocol.json value/training.json value_onpolicy/training.json value_onpolicy/audit.json td_demo/collection.json direct_dagger_labels/collection.json direct_warmup/training.json direct_warmup/dev_games.json td_long/selection.json td_qwen_mid/training.json td_qwen_mid/dev.json")
    for stage in ("td_long", "td_tc_stable"):
        paths |= under(f"{REACH}/{stage}", "training.json dev.json")
    paths |= under(f"{REACH}/td_long/source_snapshot", "reach_td.py reach_td_kernel.cu reach_td_kernel.py")
    return paths


def sha_checks():
    audit = read_json(f"{REACH}/td_audit.json")
    checks = {**audit["preservation_checks"], **read_json(f"{ABL}/protocol.json")["frozen_sha256"]}
    for key in ("primary", "TD_teacher_vs_original", "Qwen_vs_TD_teacher", "four_ply_reference_vs_original"):
        for arm in ("before", "after"):
            record = audit[key][arm]
            checks[record["path"]] = record["sha256"]
    checks[f"{BASE}/model.safetensors"] = QWEN_WEIGHTS
    checks.update(read_json(f"{PAIRED}/protocol.json")["original_sha256"])
    freeze = read_json(f"{REACH}/td_freeze.json")
    checks.update(freeze["frozen_sha256"])
    checks.update({f"{REACH}/{p}": sha for p, sha in freeze["plans_sha256"].items()})
    selection = read_json(f"{REACH}/td_long/selection.json")
    for run in (selection["first"], selection["second"]):
        prefix = run["run"]
        for path, key in (("best.pt", "best_sha256"), ("selfplay.npz", "training_archive_sha256"),
                          ("training.json", "record_sha256"), ("dev.json", "dev_report_sha256")):
            checks[f"{prefix}/{path}"] = run[key]
    checks.update({f"{REACH}/td_long/source_snapshot/{p}": sha for p, sha in selection["source_snapshot"].items()})
    board = read_json("experiments/distill_afterstate/training.json")
    for key in ("train", "dev", "row_coefficients"):
        checks[board["args"][key]] = board["input_sha256"][key]
    old = read_json("experiments/distill_benchmark/release.json")
    for stage in ("dagger", "rl"):
        checks[f"{PAIRED}/{stage}/adapter_model.safetensors"] = old[f"{stage}_adapter_sha256"]
    checks.update({r["report"]: r["sha256"] for r in old["references"].values()})
    checks.update(read_json(f"{REACH}/td_qwen_mid/training.json")["input_sha256"])
    row = read_json(f"{REACH}/value/training.json")
    checks.update({f"{REACH}/value/rows.npy": row["table_sha256"], f"{REACH}/value/value.pt": row["checkpoint_sha256"]})
    for arm, sha in read_json(f"{ABL}/verification.json")["refit_checkpoint_sha256"].items():
        checks[f"{ABL}/refit_runs/{arm}.pt"] = sha
    for line in (ROOT / ABL / "SHA256SUMS.txt").read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        checks[f"{ABL}/{name}"] = sha
    return {p.replace("\\", "/"): value for p, value in checks.items()}


def verify_qwen():
    if (ROOT / BASE / "revision.txt").read_text().strip() != REVISION:
        raise ValueError("Unexpected upstream Qwen revision")
    for name, expected in QWEN_GIT_BLOBS.items():
        content = (ROOT / BASE / name).read_bytes()
        blob = f"blob {len(content)}\0".encode() + content
        if hashlib.sha1(blob).hexdigest() != expected:
            raise ValueError(f"Upstream Git blob mismatch: {name}")


def write_archive(target, files):
    """Use fixed member timestamps and stream bytes and SHA-256 in one pass."""
    target.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with ZipFile(temporary, "w") as archive:
            for name, path in sorted(files.items()):
                info = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                info.compress_type = ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                sha = hashlib.sha256()
                size = 0
                with path.open("rb") as inp, archive.open(info, "w") as out:
                    while chunk := inp.read(1024 * 1024):
                        out.write(chunk)
                        sha.update(chunk)
                        size += len(chunk)
                entries.append({"path": name, "bytes": size, "sha256": sha.hexdigest()})
        if temporary.stat().st_size >= 2**31:
            raise ValueError(f"{target.name} exceeds 2 GiB")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return {"sha256": digest(target), "bytes": target.stat().st_size, "files": entries}


def snapshot_files():
    """Preserve the exact code recorded in the ablation audit as the live code evolves."""
    sources = {}
    for name, sha in read_json(f"{ABL}/verification.json")["source_sha256"].items():
        name = name.replace("\\", "/")
        dest = f"{ABL}/source_snapshot/{name}"
        for path in (ROOT / dest, ROOT / name, ROOT / ".runtime/release_source_originals" / name):
            if path.is_file() and digest(path) == sha:
                sources[dest] = path
                break
        else:
            raise ValueError(f"Missing audited source bytes: {name}")
    return sources


def portable_record(content):
    # Rewritten only in the distributable copy of unprotected historical run metadata.
    # The binary adapter/model files and all checksum-protected records stay byte-exact.
    return re.sub(rb'[A-Za-z]:(?:\\\\|/)[^"\n\r]*?dase7506-2048-agent-main(?:\\\\|/)', b"", content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-only", action="store_true", help="reuse the existing verified archives while refreshing the source deliverables")
    parser.add_argument("--paper-pdf", type=Path, help="publish this compiled PDF as lunwen/dase7506_report.pdf")
    options = parser.parse_args()
    repo, release = OUT / "repository", OUT / "release"
    repo.mkdir(parents=True, exist_ok=True)
    manifest_path = repo / "release-manifest.json"
    layout = asset_paths()
    checks = sha_checks()
    source = {p: ROOT / p for p in source_paths()}
    if options.paper_pdf is not None:
        with options.paper_pdf.open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                parser.error("--paper-pdf must point to a compiled PDF")
        source["lunwen/dase7506_report.pdf"] = options.paper_pdf.resolve()
    source.update(snapshot_files())
    if options.repo_only:
        assets = json.loads(manifest_path.read_text(encoding="utf8"))["assets"]
        for name, members in layout.items():
            if {f["path"] for f in assets[name]["files"]} != members or digest(release / name) != assets[name]["sha256"]:
                raise ValueError(f"Archived inputs changed: rebuild without --repo-only ({name})")
    else:
        verify_qwen()
        assets = {}
        previous = (json.loads(manifest_path.read_text(encoding="utf8"))["assets"]
                    if manifest_path.exists() else {})
        for name, members in layout.items():
            target = release / name
            old = previous.get(name)
            if (old and {f["path"] for f in old["files"]} == members and target.is_file()
                    and digest(target) == old["sha256"]
                    and all(digest(ROOT / f["path"]) == f["sha256"] for f in old["files"])):
                assets[name] = old
            else:
                assets[name] = write_archive(target, {p: ROOT / p for p in members})
            print(f"{name}: {assets[name]['bytes']:,} bytes", flush=True)
    archived = {f["path"]: f["sha256"] for asset in assets.values() for f in asset["files"]}
    if len(archived) != sum(len(f["files"]) for f in assets.values()) or archived.keys() & source.keys():
        raise ValueError("Overlapping publication paths")
    for name, sha in checks.items():
        actual = archived.get(name) or digest(source[name])
        if actual != sha:
            raise ValueError(f"Frozen checksum mismatch: {name}")
    for name, origin in source.items():
        dest = repo / name
        if origin.is_symlink() or origin.stat().st_size >= 50 * 1024**2:
            raise ValueError(f"Unexpected source file: {name}")
        content = origin.read_bytes()
        if name not in checks and (name.startswith(PAIRED + "/") or name.startswith("results/github_repro_6edd76e/")) and name.endswith((".json", ".md")):
            content = portable_record(content)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
    manifest = {"schema_version": 1, "assets": assets}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8", newline="\n")
    sums = "".join(f"{asset['sha256']}  {name}\n" for name, asset in assets.items())
    (release / "SHA256SUMS").write_text(sums, encoding="ascii", newline="\n")
    source["release-manifest.json"] = manifest_path
    extras = {p.relative_to(repo).as_posix() for p in repo.rglob("*") if p.is_file()} - source.keys()
    if extras:
        raise ValueError(f"Unexpected files in output repository: {sorted(extras)}")
    write_archive(OUT / "repository-source.zip", {p: repo / p for p in source})
    print(f"{len(source)} source files and {len(archived)} verified Release members in {OUT}")


if __name__ == "__main__":
    main()
