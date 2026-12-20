#!/usr/bin/env python3
"""
Build a full-resolution ICD hierarchy for MIMIC-IV diagnoses.

Hierarchy produced (per diagnosis):
    Diagnosis -IS_A-> ICDCategory (3-char) -IS_A-> ICDBlock (e.g. A00-A09)
                                             -IS_A-> DiseaseCategory (chapter)

ICD-10-CM codes use the hierarchy shipped in `simple-icd-10-cm`.
ICD-9-CM codes are mapped to ICD-10-CM through the CMS General Equivalence
Mappings (GEM) and then inherit that ancestry; the mapping is recorded on the
Diagnosis node (mapped_via / approximate) so it can be reported or ablated.

Setup:
    pip install simple-icd-10-cm pandas --break-system-packages
    # CMS GEM file (ICD-9-CM -> ICD-10-CM): 2018_I9gem.txt, published by CDC/NCHS and CMS, e.g. in
    # https://ftp.cdc.gov/pub/health_statistics/nchs/publications/ICD10CM/2018/

Usage:
    python build_icd_hierarchy.py \
        --d-icd d_icd_diagnoses.csv.gz \
        --gem 2018_I9gem.txt \
        --out out_csv
"""
import argparse
import os
import sys

import pandas as pd
import simple_icd_10_cm as cm


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def dot10(code: str) -> str:
    """MIMIC stores ICD-10 without the dot (A000). The library expects A00.0."""
    code = code.strip().upper()
    return code if len(code) <= 3 else code[:3] + "." + code[3:]


def ancestry(code_dotted: str):
    """Return (category, block, chapter) for a valid ICD-10-CM code, else None.

    - category : the 3-character category (the code itself if it is one)
    - block    : NEAREST enclosing block (some blocks are nested, e.g. B10 in B99)
    - chapter  : chapter number as a string
    """
    if not cm.is_valid_item(code_dotted):
        return None
    chain = [code_dotted] + cm.get_ancestors(code_dotted)  # nearest first
    cat = next((a for a in chain if cm.is_category(a)), None)
    blk = next((a for a in chain if cm.is_block(a)), None)
    chp = next((a for a in chain if cm.is_chapter(a)), None)
    if not (cat and blk and chp):
        return None
    return cat, blk, chp


def load_gem(path: str) -> dict:
    """Parse a CMS GEM file (ICD-9-CM -> ICD-10-CM).

    Line format (whitespace separated):  SOURCE  TARGET  FLAGS
    FLAGS is 5 digits: approximate, no_map, combination, scenario, choice_list.
    For each ICD-9 code keep the best single target:
      prefer mappable (no_map=0), then exact (approximate=0), then non-combination,
      then first listed. Returns {icd9_code: (icd10_code_nodot, approximate_flag)}.
    """
    best = {}
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 3:
                continue
            src, tgt, flags = parts
            if len(flags) != 5 or tgt == "NoDx":
                continue
            approx, no_map, combo = int(flags[0]), int(flags[1]), int(flags[2])
            if no_map == 1:
                continue
            rank = (approx, combo)  # lower is better; stable for ties (first wins)
            if src not in best or rank < best[src][0]:
                best[src] = (rank, tgt, approx)
    return {s: (t, a) for s, (_, t, a) in best.items()}


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d-icd", required=True, help="MIMIC-IV hosp/d_icd_diagnoses.csv(.gz)")
    ap.add_argument("--gem", required=True, help="CMS I9 GEM file, e.g. 2018_I9gem.txt")
    ap.add_argument("--out", default="out_csv")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    d = pd.read_csv(args.d_icd, dtype={"icd_code": str, "icd_version": int})
    d["icd_code"] = d["icd_code"].str.strip()
    print("Dictionary rows by version:\n", d["icd_version"].value_counts(), "\n")

    gem = load_gem(args.gem)

    rows, unmapped = [], []
    for r in d.itertuples(index=False):
        code, ver = r.icd_code, r.icd_version
        mapped_via, approx, tgt10 = "native", 0, code
        if ver == 9:
            if code not in gem:
                unmapped.append((code, ver))
                continue
            tgt10, approx = gem[code]
            mapped_via = "gem"
        anc = ancestry(dot10(tgt10))
        if anc is None:
            unmapped.append((code, ver))
            continue
        cat, blk, chp = anc
        rows.append(
            dict(
                icd_code=code,
                icd_version=ver,
                dx_key=f"{ver}:{code}",  # composite key: avoids ICD-9/10 string collisions
                long_title=r.long_title,
                mapped_via=mapped_via,
                approximate=approx,
                category=cat,
                block=blk,
                chapter=chp,
            )
        )

    dx = pd.DataFrame(rows)
    dx.to_csv(f"{args.out}/diagnosis_hierarchy.csv", index=False)

    cats = pd.DataFrame({"code": sorted(dx["category"].unique())})
    cats["name"] = cats["code"].map(cm.get_description)
    cats["block"] = cats["code"].map(dict(zip(dx["category"], dx["block"])))
    cats.to_csv(f"{args.out}/icd_category.csv", index=False)

    blks = pd.DataFrame({"code": sorted(dx["block"].unique())})
    blks["name"] = blks["code"].map(cm.get_description)
    blks["chapter"] = blks["code"].map(dict(zip(dx["block"], dx["chapter"])))
    blks.to_csv(f"{args.out}/icd_block.csv", index=False)

    chps = pd.DataFrame({"code": sorted(dx["chapter"].unique(), key=int)})
    chps["name"] = chps["code"].map(cm.get_description)
    chps.to_csv(f"{args.out}/disease_category.csv", index=False)

    pd.DataFrame(unmapped, columns=["icd_code", "icd_version"]).to_csv(
        f"{args.out}/unmapped.csv", index=False
    )

    # ---- report (put these numbers in the paper) ---------------------------------
    n = len(d)
    print(f"Diagnoses placed in hierarchy : {len(dx):,} / {n:,} ({len(dx)/n:.1%})")
    print(f"  native ICD-10-CM            : {(dx.mapped_via=='native').sum():,}")
    print(f"  ICD-9 via GEM               : {(dx.mapped_via=='gem').sum():,}"
          f"  (approximate: {int(dx.loc[dx.mapped_via=='gem','approximate'].sum()):,})")
    print(f"Unmapped (see unmapped.csv)   : {len(unmapped):,}")
    print(f"ICDCategory nodes             : {len(cats):,}")
    print(f"ICDBlock nodes                : {len(blks):,}")
    print(f"DiseaseCategory nodes         : {len(chps):,}")
    sib = dx.groupby("block").size()
    print(f"Diagnoses per block           : median {sib.median():.0f}, max {sib.max():,}")


if __name__ == "__main__":
    sys.exit(main())
