"""Generate the Jigu 11-component review dashboards.

Produces two standalone HTML artifacts:

- ``Jigu-11-Component-Dataset-Audit.html`` — dataset-level audit: split
  counts, integrity results, per-component coverage, provenance mix,
  quarantine list, and flagged images.
- ``Jigu-11-Component-Annotation-Comparison.html`` — per-image comparison
  of V1 draft vs V2 vs consolidated master vs human/V5/V9 evidence for
  every image that has non-V2 evidence or review flags.

Images are embedded as JPEG data URIs (downscaled) so the HTML files are
self-contained and offline-reviewable.
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

CLASS_NAMES = {
    1: "left_lens", 2: "right_lens", 3: "left_rim", 4: "right_rim",
    5: "bridge", 6: "left_temple", 7: "right_temple",
    8: "left_hinge", 9: "right_hinge", 10: "left_nose_pad",
    11: "right_nose_pad",
}
PALETTE = {
    1: (80, 160, 255), 2: (255, 120, 80), 3: (80, 255, 160),
    4: (160, 80, 255), 5: (255, 220, 80), 6: (120, 200, 255),
    7: (255, 160, 200), 8: (200, 255, 120), 9: (255, 120, 200),
    10: (120, 255, 255), 11: (255, 200, 120),
}
MAX_W = 800


def b64_jpeg(arr: np.ndarray, quality: int = 72, max_w: int = MAX_W) -> str:
    im = Image.fromarray(arr)
    if im.width > max_w:
        im = im.resize((max_w, int(im.height * max_w / im.width)),
                       Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def overlay(img: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    out = img.copy()
    for cid, col in PALETTE.items():
        m = mask == cid
        if m.any():
            out[m] = (out[m] * (1 - alpha) + np.array(col) * alpha).astype(np.uint8)
    unk = mask == 255
    if unk.any():
        out[unk] = (out[unk] * 0.6 + np.array([255, 255, 255]) * 0.4).astype(np.uint8)
    return out


def load_rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def mask_img(path: Path, shape) -> np.ndarray:
    m = np.array(Image.open(path))
    if m.shape != shape:
        m = np.array(Image.fromarray(m).resize(
            (shape[1], shape[0]), Image.Resampling.NEAREST))
    return m


def esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", type=Path, required=True)
    ap.add_argument("--v2-dir", type=Path,
                    default=Path.home() / "Downloads" / "Jigu-V2")
    ap.add_argument("--reports", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    master, v2, reports, out_dir = (args.master, args.v2_dir,
                                    args.reports, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    man = list(csv.DictReader(open(master / "manifests" / "dataset_manifest.csv",
                                   encoding="utf-8")))
    prov = list(csv.DictReader(open(master / "manifests" /
                                     "component_provenance.csv", encoding="utf-8")))
    quar = list(csv.DictReader(open(master / "manifests" / "quarantine.csv",
                                     encoding="utf-8")))
    conv_path = master / "reports" / "yolo_conversion_report.json"
    conv = json.loads(conv_path.read_text()) if conv_path.exists() else {}
    consol_path = reports / "consolidation_report.json"
    consol = (json.loads(consol_path.read_text())
              if consol_path.exists() else {})

    by_id = {r["id"]: r for r in man}
    prov_by_id = defaultdict(list)
    for p in prov:
        prov_by_id[p["id"]].append(p)

    # flag sets from provenance
    flagged = {pid for pid, ps in prov_by_id.items()
               if any(p["flags"] for p in ps)}
    human_ids = {r["id"] for r in man
                 if r["verification_status"] != "AUTO_PSEUDOLABEL_NOT_HUMAN_VERIFIED"}

    # ---------- per-component coverage ----------
    comp_present = Counter()
    comp_px = Counter()
    for p in prov:
        if int(p["pixels"]) > 0:
            comp_present[p["component"]] += 1
            comp_px[p["component"]] += int(p["pixels"])

    # ---------- comparison set ----------
    compare_ids = sorted(flagged | human_ids |
                         {q["id"] for q in quar} |
                         {c["id"] for c in conv.get("quarantine_candidates", [])})

    cards = []
    for rid in compare_ids:
        r = by_id.get(rid)
        if r is None:
            continue
        img_path = master / "images" / r["split"] / f"{rid}.jpg"
        m_master = master / "original_masks" / f"{rid}.png"
        m_v2 = v2 / "masks" / f"{rid}.png"
        m_prev = v2 / "previous" / f"{rid}.png"
        if not (img_path.exists() and m_master.exists()):
            continue
        img = load_rgb(img_path)
        shape = img.shape[:2]
        mm = mask_img(m_master, shape)
        mv2 = mask_img(m_v2, shape) if m_v2.exists() else None
        mpr = mask_img(m_prev, shape) if m_prev.exists() else None
        panels = [
            ("Original", b64_jpeg(img)),
            ("Master (consolidated)", b64_jpeg(overlay(img, mm))),
        ]
        if mv2 is not None:
            panels.append(("V2 proposal", b64_jpeg(overlay(img, mv2))))
        if mpr is not None:
            panels.append(("V1 draft", b64_jpeg(overlay(img, mpr))))
        flags = sorted({f for p in prov_by_id[rid] for f in
                        (p["flags"].split("|") if p["flags"] else [])})
        srcs = sorted({p["source"] for p in prov_by_id[rid]})
        cards.append({
            "id": rid, "product": r["product"], "split": r["split"],
            "view": r["view_name"], "category": r["category"],
            "status": r["verification_status"], "flags": flags,
            "sources": srcs, "pancls": "".join(
                f'<figure><img src="{u}"><figcaption>{esc(t)}</figcaption></figure>'
                for t, u in panels),
        })

    # ---------- audit HTML ----------
    integ = consol.get("checks", {}).get("integrity", {})
    splits = consol.get("checks", {}).get("splits", {})
    audit_rows = "".join(
        f"<tr><td>{esc(r['id'])}</td><td>{esc(r['product'])}</td>"
        f"<td>{esc(r['split'])}</td><td>{esc(r['view_name'])}</td>"
        f"<td>{esc(r['category'])}</td><td>{esc(r['verification_status'])}</td>"
        f"<td>{esc(r['v2_flags'])}</td></tr>" for r in man[:0])  # placeholder

    flag_counts = Counter()
    for p in prov:
        for f in (p["flags"].split("|") if p["flags"] else []):
            flag_counts[f] += 1

    comp_rows = "".join(
        f"<tr><td>{n}</td><td>{comp_present.get(n,0)}</td>"
        f"<td>{comp_px.get(n,0):,}</td></tr>"
        for n in CLASS_NAMES.values())

    src_counts = Counter(p["source"] for p in prov)
    src_rows = "".join(f"<tr><td>{esc(k)}</td><td>{v}</td></tr>"
                       for k, v in src_counts.most_common())
    flag_rows = "".join(f"<tr><td>{esc(k)}</td><td>{v}</td></tr>"
                        for k, v in flag_counts.most_common())
    quar_rows = "".join(
        f"<tr><td>{esc(q['id'])}</td><td>{esc(q.get('reason',''))}</td>"
        f"<td>{esc(q.get('product',''))}</td><td>{esc(q.get('split',''))}</td></tr>"
        for q in quar)
    cand_rows = "".join(
        f"<tr><td>{esc(c['id'])}</td><td>{esc(c['split'])}</td>"
        f"<td>{c['worst_iou']}</td></tr>"
        for c in conv.get("quarantine_candidates", []))
    adopt_rows = "".join(
        f"<tr><td>{esc(a['id'])}</td><td>{esc(a['status'])}</td>"
        f"<td>{esc(a['reviewer'])}</td><td>{a['adopted']}</td>"
        f"<td>{'' if a['lens_iou_vs_v2'] is None else round(a['lens_iou_vs_v2'],3)}</td></tr>"
        for a in consol.get("checks", {}).get("human_adoptions", []))

    audit_html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Jigu 11-Component Dataset Audit</title><style>
body{{font-family:system-ui,sans-serif;margin:2rem;background:#fafafa;color:#222}}
h1{{font-size:1.4rem}} h2{{font-size:1.1rem;margin-top:2rem}}
table{{border-collapse:collapse;margin:.6rem 0}} td,th{{border:1px solid #ccc;padding:3px 9px;font-size:.85rem}}
.cards{{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:1rem}}
.card{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:.6rem}}
.card img{{width:100%;border-radius:4px}}
.card figure{{margin:.3rem 0}}
.card figcaption{{font-size:.72rem;color:#555;text-align:center}}
.tag{{display:inline-block;background:#eef;border-radius:4px;padding:1px 6px;margin:2px;font-size:.75rem}}
small{{color:#666}}
</style></head><body>
<h1>Jigu-11-Component-Master — Dataset Audit</h1>
<p><small>Generated by scripts/jigu_master. Counts are computed from the
consolidated manifests, not estimates.</small></p>

<h2>Integrity</h2>
<table><tr><th>Check</th><th>Result</th></tr>
<tr><td>Source images SHA-256 verified</td><td>{integ.get('image_hash_ok','?')}/1000</td></tr>
<tr><td>V2 mask SHA-256 verified</td><td>{integ.get('mask_hash_ok','?')}/1000</td></tr>
<tr><td>V1 previous-mask SHA-256 verified</td><td>{integ.get('prev_hash_ok','?')}/1000</td></tr>
<tr><td>Quarantined (rejected gate)</td><td>{len(quar)}</td></tr>
<tr><td>YOLO conversion quarantine candidates</td><td>{len(conv.get('quarantine_candidates',[]))}</td></tr>
</table>

<h2>Splits (usable)</h2>
<table><tr><th>Split</th><th>Images</th><th>Products</th></tr>
{"".join(f"<tr><td>{s}</td><td>{splits.get('usable_rows',{}).get(s,'')}</td><td>{splits.get('usable_products',{}).get(s,'')}</td></tr>" for s in ('train','val','test'))}
</table>
<p><small>Expected 700/148/152 images over 175/37/38 products; one image
(real_000563) was quarantined for a rejected annotation gate.</small></p>

<h2>Per-component coverage (images with &gt;0 px)</h2>
<table><tr><th>Component</th><th>Images</th><th>Total px</th></tr>{comp_rows}</table>

<h2>Provenance (component-level)</h2>
<table><tr><th>Source</th><th>Component entries</th></tr>{src_rows}</table>

<h2>Review / conflict flags</h2>
<table><tr><th>Flag</th><th>Components</th></tr>{flag_rows}</table>

<h2>Human adoptions</h2>
<table><tr><th>Image</th><th>Status</th><th>Reviewer</th><th>Adopted</th><th>Lens IoU vs V2</th></tr>{adopt_rows}</table>

<h2>Quarantine</h2>
<table><tr><th>Image</th><th>Reason</th><th>Product</th><th>Split</th></tr>{quar_rows}</table>
<h3>Conversion quarantine candidates</h3>
<table><tr><th>Image</th><th>Split</th><th>Worst round-trip IoU</th></tr>{cand_rows}</table>

<h2>Flagged images ({len(cards)})</h2>
<div class="cards">
{"".join(f"""<div class="card"><b>{esc(c['id'])}</b>
<small>{esc(c['product'])} · {esc(c['split'])} · {esc(c['view'])} · {esc(c['category'])} · {esc(c['status'])}</small><br>
{"".join(f'<span class="tag">{esc(f)}</span>' for f in c['flags'])}
{"".join(f'<span class="tag">{esc(s)}</span>' for s in c['sources'])}
<div style="margin-top:.4rem;display:grid;grid-template-columns:1fr 1fr;gap:.4rem">{panels}</div></div>"""
for c in cards for panels in [c['pancls']])}
</div>
</body></html>"""

    (out_dir / "Jigu-11-Component-Dataset-Audit.html").write_text(
        audit_html, encoding="utf-8")

    # ---------- comparison HTML ----------
    comp_html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Jigu 11-Component Annotation Comparison</title><style>
body{{font-family:system-ui,sans-serif;margin:2rem;background:#fafafa;color:#222}}
h1{{font-size:1.4rem}} h2{{font-size:1.05rem;margin-top:1.6rem}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:.8rem}}
.panel img{{width:100%;border:1px solid #ccc;border-radius:4px}}
figcaption{{font-size:.75rem;color:#555;text-align:center}}
.tag{{display:inline-block;background:#eef;border-radius:4px;padding:1px 6px;margin:2px;font-size:.72rem}}
</style></head><body>
<h1>Jigu 11-Component — Annotation Comparison</h1>
<p><small>{len(cards)} images with human reviews, specialist evidence or
quality flags. Panels: original, consolidated master, V2 proposal, V1 draft
(where available). Colors: per-component overlay; white tint = 255 unknown.</small></p>
{"".join(f"""<h2>{esc(c['id'])} — {esc(c['product'])} · {esc(c['split'])} ·
{esc(c['view'])} · {esc(c['category'])} · {esc(c['status'])}</h2>
<div>{"".join(f'<span class="tag">{esc(f)}</span>' for f in c['flags'])}
{"".join(f'<span class="tag">{esc(s)}</span>' for s in c['sources'])}</div>
<div class="grid">{c['pancls']}</div>""" for c in cards)}
</body></html>"""
    (out_dir / "Jigu-11-Component-Annotation-Comparison.html").write_text(
        comp_html, encoding="utf-8")

    print(f"audit -> {out_dir/'Jigu-11-Component-Dataset-Audit.html'}")
    print(f"comparison -> {out_dir/'Jigu-11-Component-Annotation-Comparison.html'}")
    print(f"comparison cards: {len(cards)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
