"""
Downloads NELL candidate beliefs (cesv).
Confidence is stored as a Python list per row, e.g. [0.75, 0.75].
We take max(list) as the effective confidence.

Rows with confidence < 0.85 serve as oracle_correct=False mutations
(candidates that were not promoted to NELL's main belief set).
"""
import ast
import csv
import gzip
import hashlib
import sys
import urllib.request
from pathlib import Path

DEFAULT_ITERATION = 1110
OUT_DIR  = Path(__file__).parent.parent / "results"
OUT_PATH = OUT_DIR / f"nell_candidates_{DEFAULT_ITERATION}.csv"
MAX_ROWS = 100_000


def cesv_url(iteration: int) -> str:
    return f"http://rtw.ml.cmu.edu/resources/results/08m/NELL.08m.{iteration}.cesv.csv.gz"


def _sr_bucket(entity: str, relation: str, mod: int) -> int:
    if mod <= 0:
        return 0
    h = hashlib.sha256(f"{entity}\t{relation}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") % mod


def download_candidates(
    url: str,
    out_path: Path,
    max_rows: int = MAX_ROWS,
    sample_sr_mod: int = 0,
    sample_sr_rem: int = 0,
):
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        print(f"Already exists: {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB)")
        return

    print(f"Downloading NELL candidates from {url} ...")
    try:
        req = urllib.request.urlopen(url, timeout=180)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    written = skipped = 0
    filtered = 0

    with gzip.open(req, "rt", encoding="utf-8", errors="replace") as gz, \
         open(out_path, "w", newline="", encoding="utf-8") as out_f:

        writer = csv.writer(out_f)
        writer.writerow(
            [
                "entity",
                "relation",
                "value",
                "confidence",  # max(confidence_list)
                "confidence_list_len",
                "entity_label",
                "value_label",
                "iteration",
            ]
        )

        for i, raw_line in enumerate(gz):
            if i == 0:   # header
                continue

            parts = raw_line.rstrip("\n").split("\t")
            if len(parts) < 5:
                skipped += 1
                continue

            entity    = parts[0].strip()
            relation  = parts[1].strip()
            value     = parts[2].strip()
            iter_raw  = parts[3].strip()
            prob_raw  = parts[4].strip()

            if sample_sr_mod > 0:
                if _sr_bucket(entity, relation, sample_sr_mod) != (sample_sr_rem % sample_sr_mod):
                    filtered += 1
                    continue

            try:
                vals = ast.literal_eval(prob_raw)
                prob = max(vals) if isinstance(vals, list) else float(vals)
                iters = ast.literal_eval(iter_raw)
                iteration = str(max(iters) if isinstance(iters, list) else iters)
            except Exception:
                skipped += 1
                continue

            if not (0.0 < prob < 1.0):
                skipped += 1
                continue

            entity_label = parts[6].strip() if len(parts) > 6 else entity
            value_label  = parts[7].strip() if len(parts) > 7 else value

            clen = len(vals) if isinstance(vals, list) else 1
            writer.writerow(
                [
                    entity,
                    relation,
                    value,
                    round(prob, 6),
                    clen,
                    entity_label,
                    value_label,
                    iteration,
                ]
            )
            written += 1

            if written % 10_000 == 0:
                print(f"  {written:,} rows written ...", flush=True)

            if written >= max_rows:
                if sample_sr_mod > 0:
                    raise SystemExit(
                        f"ERROR: hit --max-rows={max_rows:,} while stable-sampling "
                        f"(--sample-sr-mod={sample_sr_mod}, --sample-sr-rem={sample_sr_rem}). "
                        "Increase --sample-sr-mod (smaller sample) or raise --max-rows."
                    )
                break

    extra = ""
    if sample_sr_mod > 0:
        extra = f"  (filtered {filtered:,} by sr_bucket mod={sample_sr_mod} rem={sample_sr_rem})"
    print(f"\nDone. {written:,} rows saved to {out_path}  (skipped {skipped:,}){extra}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--iteration", type=int, default=DEFAULT_ITERATION)
    p.add_argument("--max-rows", type=int, default=MAX_ROWS)
    p.add_argument("--sample-sr-mod", type=int, default=0,
                   help="Stable sample by (entity,relation) hash bucket modulo M (0 disables).")
    p.add_argument("--sample-sr-rem", type=int, default=0,
                   help="Keep only buckets where hash(entity,relation) % M == R.")
    args = p.parse_args()

    it = int(args.iteration)
    sample_mod = int(args.sample_sr_mod)
    sample_rem = int(args.sample_sr_rem)
    suffix = f"_sr{sample_mod}r{sample_rem}" if sample_mod > 0 else ""
    out = OUT_DIR / f"nell_candidates_{it}{suffix}.csv"
    download_candidates(
        url=cesv_url(it),
        out_path=out,
        max_rows=int(args.max_rows),
        sample_sr_mod=sample_mod,
        sample_sr_rem=sample_rem,
    )
