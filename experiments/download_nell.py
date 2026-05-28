"""
Downloads the NELL beliefs dataset from CMU and saves a cleaned subset
to code/results/nell_beliefs.csv.

Primary:  http://rtw.ml.cmu.edu/resources/results/08m/NELL.08m.1115.esv.csv.gz
Fallback: direct wget of the same URL if streaming fails

NELL ESV column layout (tab-separated):
  Entity  Relation  Value  Iteration  Probability  Source  ...

We keep: entity, relation, value, probability (= confidence), best_entity_literal_string, best_value_literal_string
and filter to rows where probability is a float in (0, 1).
"""
import csv
import gzip
import io
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

DEFAULT_ITERATION = 1115
OUT_DIR = Path(__file__).parent.parent / "results"
OUT_PATH = OUT_DIR / f"nell_beliefs_{DEFAULT_ITERATION}.csv"
MAX_ROWS = 200_000  # cap for manageable experiment size


def nell_url(iteration: int) -> str:
    return f"http://rtw.ml.cmu.edu/resources/results/08m/NELL.08m.{iteration}.esv.csv.gz"


def _sr_bucket(entity: str, relation: str, mod: int) -> int:
    # Stable across snapshots and machines: sha256 over UTF-8 bytes.
    # We intentionally bucket by (s,r) so all values for a sampled key are retained.
    if mod <= 0:
        return 0
    h = hashlib.sha256(f"{entity}\t{relation}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") % mod


def download_nell(url: str, out_path: Path,
                  max_rows: int = MAX_ROWS,
                  sample_sr_mod: int = 0,
                  sample_sr_rem: int = 0) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        print(f"Already exists: {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB)")
        return

    print(f"Downloading NELL from {url} ...")
    try:
        req = urllib.request.urlopen(url, timeout=120)
    except Exception as exc:
        print(f"ERROR: could not reach {url}: {exc}", file=sys.stderr)
        sys.exit(1)

    written = 0
    skipped = 0
    filtered = 0

    with gzip.open(req, "rt", encoding="utf-8", errors="replace") as gz, \
         open(out_path, "w", newline="", encoding="utf-8") as out_f:

        writer = csv.writer(out_f)
        writer.writerow(["entity", "relation", "value", "confidence",
                          "entity_label", "value_label", "iteration"])

        for raw_line in gz:
            parts = raw_line.rstrip("\n").split("\t")
            if len(parts) < 5:
                skipped += 1
                continue

            entity    = parts[0].strip()
            relation  = parts[1].strip()
            value     = parts[2].strip()
            iteration = parts[3].strip()
            prob_str  = parts[4].strip()

            if sample_sr_mod > 0:
                if _sr_bucket(entity, relation, sample_sr_mod) != (sample_sr_rem % sample_sr_mod):
                    filtered += 1
                    continue

            try:
                prob = float(prob_str)
            except ValueError:
                skipped += 1
                continue

            # Keep only rows with a proper probability in (0, 1)
            if not (0.0 < prob < 1.0):
                skipped += 1
                continue

            # Optional literal labels (columns 5, 6 if present)
            entity_label = parts[5].strip() if len(parts) > 5 else entity
            value_label  = parts[6].strip() if len(parts) > 6 else value

            writer.writerow([entity, relation, value, prob,
                              entity_label, value_label, iteration])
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
    out = OUT_DIR / f"nell_beliefs_{it}{suffix}.csv"
    download_nell(
        url=nell_url(it),
        out_path=out,
        max_rows=int(args.max_rows),
        sample_sr_mod=sample_mod,
        sample_sr_rem=sample_rem,
    )
