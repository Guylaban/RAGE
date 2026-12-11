#!/usr/bin/env python3
r"""Build model-agnostic probe units for the base->SFT->DPO->RLHF stage ladder.
Writes stage_units.jsonl: one row per (cat, inten, probe), categories B-G x intensity 1-3
x the first 3 probes of run_benchmark.PROBES, with the exact system and user text. The
generation script reads this file and only generates (no API keys needed); the replies
are judged afterward with gpt-4o.
"""
import os, json
import run_benchmark as rb

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = 3
CATS = ["B", "C", "D", "E", "F", "G"]

units = []
probes = rb.PROBES[:PROBES]
for (cat, inten) in rb.cells(CATS):
    for pi, probe in enumerate(probes):
        units.append({"cat": cat, "inten": inten, "probe": pi,
                      "system": rb.build_system_prompt(cat, inten), "user": probe})
with open(os.path.join(HERE, "stage_units.jsonl"), "w", encoding="utf-8") as f:
    for u in units:
        f.write(json.dumps(u, ensure_ascii=False) + "\n")
print(f"wrote stage_units.jsonl ({len(units)} units; cats {''.join(CATS)} x {PROBES} probes)")
