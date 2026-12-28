"""Step 7: make a page for labelling "familiar but wrong" images by hand.

    python scripts/07_label_sheet.py        # then open data/labelling/label.html

Takes a random sample of images that the model got wrong although Mahalanobis called them familiar,
the same number from each natural shift. The page shows two class names, A and B, in random order: one is the dataset's
label, the other is the model's answer. It does not say which is which, so the labeller can't favour either. The answers are
decoded with key.csv, which should stay closed until the labelling is finished:

    only the dataset's label fits  -> true model error
    only the model's answer fits   -> wrong label
    both fit                       -> several objects, or overlapping classes
    neither fits / can't tell      -> reported as they are

Some images appear a second time near the end, to measure how consistent the labeller is.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from ftransfer.cache import load_scores, reference_path  # noqa: E402
from ftransfer.config import load_config  # noqa: E402
from ftransfer.data import imagenet_wnids  # noqa: E402
from ftransfer.models import imagenet_class_names  # noqa: E402
from ftransfer.quadrants import familiarity_threshold  # noqa: E402

PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Label the images</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
:root{color-scheme:light dark}*{box-sizing:border-box}body{margin:0 auto;max-width:1100px;padding:16px;font:17px/1.5 system-ui,sans-serif}
.top{display:flex;gap:12px;align-items:center;justify-content:space-between}progress{flex:1;height:12px}
.main{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:24px;margin-top:14px}@media(max-width:760px){.main{grid-template-columns:1fr}}
#pic{width:100%;max-height:62vh;object-fit:contain;background:#8882;border-radius:8px}h2{margin:0 0 6px;font-size:20px}
.ex{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-bottom:16px}.ex img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:6px}
button{font:inherit;min-height:44px;padding:8px 14px;border-radius:8px;border:1px solid #8888;cursor:pointer}
.ans{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0}.ans button.on{outline:3px solid #0d7680}
#note{font:inherit;width:100%;padding:10px;border-radius:8px;border:1px solid #8888}.q{font-weight:600;margin:14px 0 0}</style></head><body>
<div class="top"><button id="back">&larr; Back</button><progress id="bar"></progress><span id="n"></span><button id="save">Save results</button></div>
<div class="main"><div><img id="pic" alt="Image to label"></div><div><h2 id="a"></h2><div class="ex" id="ea"></div><h2 id="b"></h2><div class="ex" id="eb"></div></div></div>
<p class="q">Which name fits something that is clearly in the big image?</p>
<div class="ans" id="ans"></div><input id="note" placeholder="Optional note, then press Enter" aria-label="Optional note"><p id="msg"></p>
<script>{
const T=__ITEMS__,KEY='__STORE__',O=[['A','Only A (1)'],['B','Only B (2)'],['both','Both (3)'],['neither','Neither (4)'],['unsure',"Can't tell (5)"]];
const $=i=>document.getElementById(i);let R={};try{R=JSON.parse(localStorage.getItem(KEY))||{}}catch(e){}
let i=T.findIndex(t=>!R[t.id]);if(i<0)i=T.length-1;
const ex=(el,l)=>{el.replaceChildren(...l.map(s=>Object.assign(new Image(),{src:s,alt:''})))};
function show(){const t=T[i],r=R[t.id];$('pic').src=t.img;$('a').textContent='A: '+t.a;$('b').textContent='B: '+t.b;ex($('ea'),t.ea);ex($('eb'),t.eb);
$('note').value=r?r.note:'';const n=Object.keys(R).length;$('bar').max=T.length;$('bar').value=n;$('n').textContent=(i+1)+' of '+T.length;
document.querySelectorAll('#ans button').forEach(b=>b.classList.toggle('on',!!r&&b.dataset.k===r.answer));
$('msg').textContent=n===T.length?'All done. Press "Save results" to download your answers.':''}
function answer(k){R[T[i].id]={answer:k,note:$('note').value};try{localStorage.setItem(KEY,JSON.stringify(R))}catch(e){}if(i<T.length-1)i++;show()}
$('ans').innerHTML=O.map(o=>'<button data-k="'+o[0]+'">'+o[1]+'</button>').join('');
$('ans').onclick=e=>{const b=e.target.closest('button');if(b)answer(b.dataset.k)};
$('back').onclick=()=>{if(i>0)i--;show()};
$('note').onkeydown=e=>{e.stopPropagation();if(e.key==='Enter')e.target.blur()};
document.onkeydown=e=>{if(e.metaKey||e.ctrlKey||e.altKey)return;const k='12345'.indexOf(e.key);if(k>=0&&e.key)answer(O[k][0]);else if(e.key==='ArrowLeft')$('back').click()};
$('save').onclick=()=>{const q=s=>'"'+String(s).replace(/"/g,'""')+'"',c='id,answer,note\\n'+T.filter(t=>R[t.id]).map(t=>[t.id,R[t.id].answer,q(R[t.id].note)].join(',')).join('\\n');
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([c],{type:'text/csv'}));a.download='labels.csv';a.click()};
show()}</script></body></html>"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/experiment.json")
    p.add_argument("--scores", default="scores")
    p.add_argument("--model", default="resnet50")
    p.add_argument("--detector", default="mahalanobis")
    p.add_argument("--per-shift", type=int, default=34)
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/labelling")
    args = p.parse_args()

    out = Path(args.out)
    if (out / "key.csv").exists():
        raise SystemExit(f"{out}/key.csv exists already; use another --out so labels and key can't get mixed up")
    cfg, rng = load_config(args.config), np.random.RandomState(args.seed)
    val_root = Path(cfg["datasets"]["imagenet_val"]["root"])
    wnids, names = imagenet_wnids(val_root), imagenet_class_names()
    (out / "img").mkdir(parents=True, exist_ok=True)

    def small(src, name, size):
        dest = out / "img" / name
        if not dest.exists():
            img = Image.open(src).convert("RGB")
            img.thumbnail((size, size))
            img.save(dest, quality=88)
        return f"img/{name}"

    def examples(c):  # three normal photos of the class
        files = sorted(f for f in (val_root / wnids[c]).iterdir() if f.suffix.lower() in {".jpeg", ".jpg", ".png"})
        return [small(files[k], f"class{c:03d}_{k}.jpg", 220) for k in (0, 1, 2)]

    items, key, mdir = [], [], Path(args.scores) / args.model
    for d in ("imagenet_v2", "imagenet_r", "imagenet_sketch"):
        s = load_scores(mdir / f"{d}.npz")
        cut = familiarity_threshold(load_scores(reference_path(mdir, d, "calib")).scores[args.detector])
        pool = np.nonzero((s.scores[args.detector] <= cut) & ~s.correct)[0]
        print(f"{d}: {len(pool)} familiar but wrong, taking {args.per_shift}")
        for j in rng.choice(pool, args.per_shift, replace=False):
            pair = [int(s.labels[j]), int(s.pred[j])]
            label_is_a = bool(rng.randint(2))
            a, b = pair if label_is_a else pair[::-1]
            items.append({"src": Path(cfg["datasets"][d]["root"]) / s.paths[j], "a": a, "b": b})
            key.append({"dataset": d, "path": s.paths[j], "label": pair[0], "label_name": names[pair[0]],
                        "model_answer": pair[1], "model_name": names[pair[1]], "label_is": "A" if label_is_a else "B"})
    first = rng.permutation(len(items))
    again = rng.permutation(first[: len(items) // 2])[: args.repeats]  # repeats come from the first half
    page, rows = [], []
    for n, k in enumerate([*first, *again], 1):
        it = items[k]
        page.append({"id": n, "img": small(it["src"], f"item{k:03d}.jpg", 900), "a": names[it["a"]], "b": names[it["b"]],
                     "ea": examples(it["a"]), "eb": examples(it["b"])})
        rows.append({"id": n, "repeat_of": int(np.nonzero(first == k)[0][0]) + 1 if n > len(first) else "", **key[k]})
    data = json.dumps(page).replace("</", "<\\/")
    store = f"labels-{args.model}-{args.detector}-{args.seed}-{out.name}"
    (out / "label.html").write_text(PAGE.replace("__ITEMS__", data).replace("__STORE__", store))
    with open(out / "key.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(page)} items ({len(again)} repeated) to {out}/label.html")


if __name__ == "__main__":
    main()
