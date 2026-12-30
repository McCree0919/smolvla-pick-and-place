"""Experiment paths and a minimal safe interface to the frozen upstream features."""
import json, hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/stage4"
DATA=ROOT/"data/multi"
OBJECTS=['alphabet soup','cream cheese','salad dressing','bbq sauce','ketchup','tomato sauce','butter','milk','chocolate pudding','orange juice']
TASKS=[f"pick up the {x} and place it in the basket" for x in OBJECTS]
def digest(p):
    with open(p,"rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def read(p): return json.loads(p.read_text(encoding="utf-8-sig"))
def save(p,d):
    tmp=p.with_suffix(".part")
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(p)
def source(k,split="train"):return DATA/f"t{k}_{split}.npz"
def cache(k):return DATA/f"siglip_{k}.pt"
