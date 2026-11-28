"""Durable, owner-scoped internal reconstruction queue on a private persistent volume."""
import hashlib
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


class Jobs:
    def __init__(self,path,limit=2):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.limit=limit
        with self.db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS reconstruction_jobs(
             id TEXT PRIMARY KEY,owner TEXT NOT NULL, idem TEXT NOT NULL,digest TEXT NOT NULL,
             payload TEXT NOT NULL,state TEXT NOT NULL, lease TEXT, deadline REAL, attempts INTEGER DEFAULT 0,
             confirmed TEXT, result TEXT, error TEXT, UNIQUE(owner,idem))""")

    @contextmanager
    def db(self):
        db=sqlite3.connect(self.path,timeout=15)
        db.row_factory=sqlite3.Row
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        finally:
            db.close()

    def create(self,owner,key,payload):
        raw=json.dumps(payload,sort_keys=True)
        digest=hashlib.sha256(raw.encode()).hexdigest()
        with self.db() as db:
            old=db.execute("SELECT id,digest FROM reconstruction_jobs WHERE owner=? AND idem=?",(owner,key)).fetchone()
            if old:
                if old["digest"]!=digest: raise ValueError("Idempotency key already identifies different inputs")
                return old["id"]
            job=uuid.uuid4().hex
            db.execute("INSERT INTO reconstruction_jobs(id,owner,idem,digest,payload,state) VALUES(?,?,?,?,?,'uploaded')",
                       (job,owner,key,digest,raw))
            return job

    def get(self,job,owner,admin=False):
        with self.db() as db:
            row=db.execute("SELECT * FROM reconstruction_jobs WHERE id=? AND (owner=? OR ?)",(job,owner,admin)).fetchone()
        if row is None: raise KeyError("Unknown reconstruction")
        return dict(row)

    def claim(self,timeout=300):
        with self.db() as db:
            db.execute("""UPDATE reconstruction_jobs SET state=CASE WHEN attempts>=3 THEN 'failed'
                       WHEN confirmed IS NULL THEN 'uploaded' ELSE 'selecting_template' END,
                       lease=NULL,deadline=NULL,error='worker_lease_expired' WHERE lease IS NOT NULL AND deadline<?""",(time.time(),))
            if db.execute("SELECT COUNT(*) FROM reconstruction_jobs WHERE lease IS NOT NULL").fetchone()[0]>=self.limit:
                return None
            row=db.execute("""SELECT * FROM reconstruction_jobs WHERE state IN ('uploaded','selecting_template')
                              AND lease IS NULL ORDER BY rowid LIMIT 1""").fetchone()
            if row is None: return None
            token=uuid.uuid4().hex
            db.execute("UPDATE reconstruction_jobs SET lease=?,deadline=?,attempts=attempts+1 WHERE id=?",
                       (token,time.time()+timeout,row["id"]))
            return dict(row)|{"lease":token}

    def advance(self,job,token,state,result=None,error=None):
        transitions={"uploaded":["validating_references"],"validating_references":["segmenting"],
                     "segmenting":["measuring"],"measuring":["awaiting_confirmation"],"selecting_template":["deforming"],
                     "deforming":["validating"],"validating":["awaiting_review"]}
        with self.db() as db:
            row=db.execute("SELECT state FROM reconstruction_jobs WHERE id=? AND lease=? AND deadline>=?",
                           (job,token,time.time())).fetchone()
            if not row or (state!="failed" and state not in transitions.get(row[0],[])):
                raise ValueError("Stale worker or invalid transition")
            release=state in ("failed","awaiting_review","awaiting_confirmation")
            db.execute("""UPDATE reconstruction_jobs SET state=?,result=COALESCE(?,result),error=?,
               lease=CASE WHEN ? THEN NULL ELSE lease END,deadline=CASE WHEN ? THEN NULL ELSE deadline END WHERE id=?""",
               (state,json.dumps(result) if result is not None else None,error,release,release,job))

    def action(self,job,owner,action,admin=False,values=None):
        with self.db() as db:
            row=db.execute("SELECT * FROM reconstruction_jobs WHERE id=? AND (owner=? OR ?)",(job,owner,admin)).fetchone()
            if not row: raise KeyError("Unknown reconstruction")
            state=row["state"]
            if action=="confirm" and state=="awaiting_confirmation": next_state="selecting_template"
            elif action=="accept_internal_review" and admin and state=="awaiting_review": next_state="completed"
            elif action=="cancel" and state not in ("completed","cancelled"): next_state="cancelled"
            elif action=="retry" and state=="failed": next_state="selecting_template" if row["confirmed"] else "uploaded"
            else: raise ValueError("Action unavailable in current state")
            db.execute("""UPDATE reconstruction_jobs SET state=?,lease=NULL,deadline=NULL,error=NULL,
                       attempts=0,confirmed=COALESCE(?,confirmed) WHERE id=?""",
                       (next_state,json.dumps(values) if action=="confirm" else None,job))
