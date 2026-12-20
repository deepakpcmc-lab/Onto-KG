#!/usr/bin/env python3
"""
load_neo4j.py - build a CLEAN OntoKG-Med graph in Neo4j from the same files the experiments use.

Graph (same universe as run_experiments.py):
  (:Admission {hadm_id})-[:HAS_DIAGNOSIS]->(:Diagnosis {dx_key, icd_code, icd_version, title, mapped_via, approximate})
  (:Diagnosis)-[:IS_A]->(:ICDCategory {code,name})-[:IS_A]->(:ICDBlock {code,name})-[:IS_A]->(:DiseaseCategory {code,name})

Safety: it refuses to load into a database that already contains Diagnosis/Admission nodes,
and it never deletes anything. Use a NEW database (or a new DBMS in Neo4j Desktop).

Usage (terminal; the password is asked interactively if --password is omitted):
  python load_neo4j.py --diagnoses-icd hosp/diagnoses_icd.csv.gz  # or .csv \
      --hierarchy out_csv/diagnosis_hierarchy.csv --category out_csv/icd_category.csv \
      --block out_csv/icd_block.csv --chapter out_csv/disease_category.csv \
      --uri bolt://127.0.0.1:7687 --user neo4j --database ontokgmed
  add --dry-run to only build the batches and print the counts (no Neo4j needed).
"""
import argparse
import getpass
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ontokg_common import load_graph


def chunks(rows, n):
    for i in range(0, len(rows), n):
        yield rows[i:i + n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagnoses-icd", required=True)
    ap.add_argument("--hierarchy", required=True)
    ap.add_argument("--category", required=True)
    ap.add_argument("--block", required=True)
    ap.add_argument("--chapter", required=True)
    ap.add_argument("--uri", default="bolt://127.0.0.1:7687")
    ap.add_argument("--user", default="neo4j")
    ap.add_argument("--password", default=None)
    ap.add_argument("--database", default="ontokgmed")
    ap.add_argument("--max-admissions", type=int, default=None)
    ap.add_argument("--batch", type=int, default=20000)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    G = load_graph(a.diagnoses_icd, a.hierarchy, a.max_admissions, seed=0)
    h = pd.read_csv(a.hierarchy, dtype={"icd_code": str, "chapter": str}).drop_duplicates("dx_key")
    h = h.set_index("dx_key").loc[G["dx_keys"]]

    cat = pd.read_csv(a.category, dtype=str)
    blk = pd.read_csv(a.block, dtype=str)
    chp = pd.read_csv(a.chapter, dtype=str)
    used_cat, used_blk = set(h["category"]), set(h["block"])
    cat = cat[cat["code"].isin(used_cat)]
    blk = blk[blk["code"].isin(used_blk)]
    chp = chp[chp["code"].isin(set(h["chapter"]))]

    dx_rows = [dict(dx_key=k, icd_code=r.icd_code, icd_version=int(r.icd_version), title=str(r.long_title),
                    mapped_via=r.mapped_via, approximate=int(r.approximate), category=r.category)
               for k, r in zip(G["dx_keys"], h.itertuples())]
    adm_rows = [dict(hadm_id=int(x)) for x in G["adm_ids"]]
    edge_rows = [dict(a=int(G["adm_ids"][i]), d=G["dx_keys"][j]) for i, j in G["adm_dx"]]
    cat_rows = cat.to_dict("records")       # code, name, block
    blk_rows = blk.to_dict("records")       # code, name, chapter
    chp_rows = chp.to_dict("records")       # code, name

    print(f"Admission {len(adm_rows):,} | Diagnosis {len(dx_rows):,} | HAS_DIAGNOSIS {len(edge_rows):,}")
    print(f"ICDCategory {len(cat_rows):,} | ICDBlock {len(blk_rows):,} | DiseaseCategory {len(chp_rows):,}")
    if a.dry_run:
        print("dry run: nothing written")
        return

    from neo4j import GraphDatabase
    pw = a.password or getpass.getpass("Neo4j password: ")
    driver = GraphDatabase.driver(a.uri, auth=(a.user, pw), connection_timeout=15)
    driver.verify_connectivity()

    # new database (needs an edition with multi-database support; otherwise use a new DBMS)
    if a.database != "neo4j":
        try:
            with driver.session(database="system") as s:
                s.run(f"CREATE DATABASE `{a.database}` IF NOT EXISTS WAIT 60").consume()
        except Exception as e:
            sys.exit(f"Could not create database '{a.database}': {e}\n"
                     "This edition may allow only one user database. Create a NEW DBMS in Neo4j Desktop and "
                     "run again with --database neo4j (the loader still refuses a non-empty database).")

    def run(q, **p):
        with driver.session(database=a.database) as s:
            return s.run(q, **p).consume()

    with driver.session(database=a.database) as s:
        busy = s.run("MATCH (n) WHERE n:Diagnosis OR n:Admission RETURN count(n) AS c").single()["c"]
    if busy:
        sys.exit(f"Database '{a.database}' already has {busy:,} Diagnosis/Admission nodes: refusing to load.")

    for q in ["CREATE CONSTRAINT adm_id IF NOT EXISTS FOR (n:Admission) REQUIRE n.hadm_id IS UNIQUE",
              "CREATE CONSTRAINT dx_key IF NOT EXISTS FOR (n:Diagnosis) REQUIRE n.dx_key IS UNIQUE",
              "CREATE CONSTRAINT cat_code IF NOT EXISTS FOR (n:ICDCategory) REQUIRE n.code IS UNIQUE",
              "CREATE CONSTRAINT blk_code IF NOT EXISTS FOR (n:ICDBlock) REQUIRE n.code IS UNIQUE",
              "CREATE CONSTRAINT chp_code IF NOT EXISTS FOR (n:DiseaseCategory) REQUIRE n.code IS UNIQUE"]:
        run(q)

    t0 = time.time()
    for b in chunks(chp_rows, a.batch):
        run("UNWIND $rows AS r MERGE (c:DiseaseCategory {code: r.code}) SET c.name = r.name", rows=b)
    for b in chunks(blk_rows, a.batch):
        run("""UNWIND $rows AS r MERGE (k:ICDBlock {code: r.code}) SET k.name = r.name
               WITH k, r MATCH (c:DiseaseCategory {code: r.chapter}) MERGE (k)-[:IS_A]->(c)""", rows=b)
    for b in chunks(cat_rows, a.batch):
        run("""UNWIND $rows AS r MERGE (k:ICDCategory {code: r.code}) SET k.name = r.name
               WITH k, r MATCH (p:ICDBlock {code: r.block}) MERGE (k)-[:IS_A]->(p)""", rows=b)
    print(f"hierarchy nodes loaded ({time.time()-t0:.0f}s)")

    for b in chunks(dx_rows, a.batch):
        run("""UNWIND $rows AS r
               CREATE (d:Diagnosis {dx_key: r.dx_key, icd_code: r.icd_code, icd_version: r.icd_version,
                                    title: r.title, mapped_via: r.mapped_via, approximate: r.approximate})
               WITH d, r MATCH (k:ICDCategory {code: r.category}) CREATE (d)-[:IS_A]->(k)""", rows=b)
    print(f"Diagnosis nodes loaded ({time.time()-t0:.0f}s)")

    for b in chunks(adm_rows, a.batch):
        run("UNWIND $rows AS r CREATE (:Admission {hadm_id: r.hadm_id})", rows=b)
    done = 0
    for b in chunks(edge_rows, a.batch):
        run("""UNWIND $rows AS r MATCH (a:Admission {hadm_id: r.a}) MATCH (d:Diagnosis {dx_key: r.d})
               CREATE (a)-[:HAS_DIAGNOSIS]->(d)""", rows=b)
        done += len(b)
        if (done // a.batch) % 25 == 0:
            print(f"  edges {done:,}/{len(edge_rows):,} ({time.time()-t0:.0f}s)")

    with driver.session(database=a.database) as s:
        print("\nVerification:")
        for label in ["Admission", "Diagnosis", "ICDCategory", "ICDBlock", "DiseaseCategory"]:
            print(f"  {label:16s}", s.run(f"MATCH (n:{label}) RETURN count(n) AS c").single()["c"])
        print("  HAS_DIAGNOSIS    ", s.run("MATCH ()-[r:HAS_DIAGNOSIS]->() RETURN count(r) AS c").single()["c"])
        print("  Diagnosis w/o IS_A:",
              s.run("MATCH (d:Diagnosis) WHERE NOT (d)-[:IS_A]->() RETURN count(d) AS c").single()["c"])
    driver.close()


if __name__ == "__main__":
    main()
