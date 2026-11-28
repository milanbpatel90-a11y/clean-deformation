"""Ownership and integrity records for official GLBs, separate from review outputs."""
import hashlib
import re
import sqlite3
from pathlib import Path


def record(output,filename,owner,template,approved):
    if template not in approved or not re.fullmatch(r"[a-f0-9]{12}\.glb",filename):
        raise ValueError("Official asset requires an approved template and generation identifier")
    path=Path(output)/filename
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    with sqlite3.connect(Path(output)/".asset-access.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS official(name TEXT PRIMARY KEY, owner TEXT, digest TEXT, template TEXT)")
        db.execute("INSERT INTO official VALUES(?,?,?,?)",(filename,str(owner),digest,template))


def resolve(output,filename,user,approved,download):
    if (download and user["role"]!="owner") or not re.fullmatch(r"[a-f0-9]{12}\.glb",filename):
        raise KeyError("Unavailable asset")
    path=Path(output)/filename
    dbpath=Path(output)/".asset-access.sqlite"
    if not dbpath.exists() or not path.is_file(): raise KeyError("Unavailable asset")
    with sqlite3.connect(dbpath) as db:
        row=db.execute("SELECT owner,digest,template FROM official WHERE name=?",(filename,)).fetchone()
    if not row or row[2] not in approved or (user["role"]!="owner" and str(user["id"])!=row[0]):
        raise KeyError("Unavailable asset")
    if hashlib.sha256(path.read_bytes()).hexdigest()!=row[1]: raise KeyError("Unavailable asset")
    return path
