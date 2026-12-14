"""Private review reconstruction jobs. No route promotes their artifacts to official inventory."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import APIRouter,Depends,File,Form,HTTPException,UploadFile
from fastapi.responses import FileResponse

from backend.auth import require_roles
from backend.geometry_fitting.jobs import Jobs
from backend.geometry_fitting.projection import VIEWS
from backend.measurement.calibration import Calibration,FIELDS

router=APIRouter(prefix="/api/reconstruction",tags=["internal reconstruction"])
write_user=require_roles("owner","editor","operator")
read_user=require_roles("owner","editor","operator","viewer")


def private_root():
    return Path(os.environ.get("JIGU_RECONSTRUCTION_ROOT","storage/reconstruction")).resolve()


def queue():
    return Jobs(private_root()/"jobs.sqlite")


def owned(job,user):
    try: return queue().get(job,str(user["id"]),user["role"]=="owner")
    except KeyError: raise HTTPException(404,"Unknown reconstruction")


@router.post("")
async def submit(images:list[UploadFile]=File(...),views_json:str=Form(...),idempotency_key:str=Form(min_length=1,max_length=128),
                 authorized_internal_processing:bool=Form(...),user:dict=Depends(write_user)):
    try: views=json.loads(views_json)
    except ValueError: raise HTTPException(422,"Invalid view labels")
    if not authorized_internal_processing: raise HTTPException(422,"Internal processing authorization required")
    if not isinstance(views,list) or not 1<=len(views)==len(images)<=5 or any(not isinstance(v,str) or v not in VIEWS for v in views) or "front" not in views or len(set(views))!=len(views):
        raise HTTPException(422,"Submit a front view and unique supported view labels")
    directory=private_root()/"inputs"/hashlib.sha256(str(user["id"]).encode()).hexdigest()
    directory.mkdir(parents=True,exist_ok=True)
    payload=[]
    for label,upload in zip(views,images):
        data=await upload.read(8*1024*1024+1)
        if not data or len(data)>8*1024*1024: raise HTTPException(422,"Each reference must be 1 byte to 8 MiB")
        digest=hashlib.sha256(data).hexdigest()
        path=directory/digest
        if not path.exists():
            with NamedTemporaryFile(dir=directory,delete=False) as tmp:
                temp=Path(tmp.name)
                try: tmp.write(data)
                except BaseException:
                    tmp.close();temp.unlink(missing_ok=True);raise
            try: temp.replace(path)
            finally: temp.unlink(missing_ok=True)
        payload.append(dict(view=label,sha256=digest,path=str(path)))
    try: job=queue().create(str(user["id"]),idempotency_key,payload)
    except ValueError as exc: raise HTTPException(409,str(exc))
    return {"id":job,"status_url":f"/api/reconstruction/{job}"}


@router.get("/{job}")
def status(job:str,user:dict=Depends(read_user)):
    row=owned(job,user)
    result=json.loads(row["result"] or "{}")
    result.pop("private_artifact",None)
    return dict(id=job,state=row["state"],attempts=row["attempts"],result=result,
                error={"code":row["error"]} if row["error"] else None,commercially_approved=False)


@router.post("/{job}/{operation}")
def change(job:str,operation:str,values:dict|None=None,user:dict=Depends(write_user)):
    owned(job,user)
    if operation=="confirm":
        try:
            data=values or {}
            dims=Calibration(**{k:data[k] for k in FIELDS}).anchors()
            if len(dims)!=5: raise ValueError("Five verified dimensions required")
            color=data.get("frame_color","#ad8c80")
            if len(color)!=7 or not color.startswith("#"): raise ValueError("Expected RGB hex")
            bytes.fromhex(color[1:])
            options={}
            if "rim_thickness" in data:
                options["rim_thickness"]=Calibration(rim_thickness=data["rim_thickness"]).rim_thickness
            if "lens_color" in data:
                import re
                if not re.fullmatch(r"#[0-9a-fA-F]{6}",data["lens_color"]): raise ValueError("Invalid lens tint")
                options["lens_color"]=data["lens_color"]
            if "lens_opacity" in data:
                opacity=float(data["lens_opacity"])
                if not 0<=opacity<=1: raise ValueError("Invalid lens opacity")
                options["lens_opacity"]=opacity
            values=dims|options|dict(material=data.get("material"),family=data.get("family"),frame_color=color)
        except (KeyError,TypeError,ValueError) as exc: raise HTTPException(422,str(exc))
    try: queue().action(job,str(user["id"]),operation,user["role"]=="owner",values)
    except ValueError as exc: raise HTTPException(409,str(exc))
    return status(job,user)


@router.get("/{job}/preview.glb")
def preview(job:str,user:dict=Depends(read_user)):
    row=owned(job,user)
    if row["state"] not in ("awaiting_review","completed"): raise HTTPException(404,"No validated preview")
    result=json.loads(row["result"])
    path=private_root()/"artifacts"/result["private_artifact"]
    if not path.is_file(): raise HTTPException(404,"No validated preview")
    return FileResponse(path,media_type="model/gltf-binary",headers={"Cache-Control":"private, no-store"})
