"""
add_roc_to_deck.py - puts your real ROC images and AUC numbers into the deck.

Run AFTER roc_auc.py and train_compare_auc.py, from F_project/hardware/:
    python add_roc_to_deck.py --deck Vishal_Basapure_Capstone_P3.pptx

Writes a NEW file  <deck>_with_roc.pptx  (your deck is not overwritten).
Missing result files are skipped, so you can run it after either script.
"""
import argparse
from pathlib import Path

import pandas as pd
from pptx import Presentation

ap = argparse.ArgumentParser()
ap.add_argument("--deck", default="Vishal_Basapure_Capstone_P3.pptx")
ap.add_argument("--roc", default="roc_outputs")
args = ap.parse_args()

roc = Path(args.roc)
deck = Path(args.deck)
if not deck.exists():
    raise SystemExit(f"{deck} not found. Copy the .pptx into this folder or pass --deck with its full path.")
prs = Presentation(str(deck))

IMAGES = {"ROC_LEFT": "roc_uci_cnn.png", "ROC_RIGHT": "roc_all_models_macro.png",
          "ROC_COMPARE": "roc_model_compare_uci.png"}


def fmt(v, nd=3):
    try:
        return "-" if pd.isna(v) else f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "-"


def set_cell(table, r, c, text):
    p = table.cell(r, c).text_frame.paragraphs[0]
    if p.runs:
        p.runs[0].text = text
        for x in p.runs[1:]:
            x.text = ""
    else:
        p.text = text


# ---- values from roc_auc.py
auc_vals = None
if (roc / "auc_summary.csv").exists():
    res = pd.read_csv(roc / "auc_summary.csv")
    def auc_of(ds, mdl):
        m = res[res["dataset"].str.startswith(ds) & res["model"].str.startswith(mdl)]
        return fmt(m["macro_AUC"].iloc[0]) if len(m) else "-"
    own = res.loc[~res["dataset"].str.startswith("UCI"), "dataset"]
    own = own.iloc[0] if len(own) else "zzz"
    auc_vals = [auc_of("UCI", "Frozen"), auc_of(own, "1"), auc_of(own, "2"), auc_of(own, "3")]

# ---- values from train_compare_auc.py
cmp_rows = None
if (roc / "uci_model_comparison.csv").exists():
    c = pd.read_csv(roc / "uci_model_comparison.csv")
    cmp_rows = []
    for name in ["1D-CNN", "LSTM", "Random Forest", "SVM"]:
        r = c[c["model"].str.startswith(name)]
        if not len(r):
            cmp_rows.append(["-"] * 4); continue
        r = r.iloc[0]
        cv = "-"
        if "cv5_auc_mean" in r and not pd.isna(r["cv5_auc_mean"]):
            cv = f"{r['cv5_auc_mean']:.3f} ± {r['cv5_auc_std']:.3f}"
        cmp_rows.append([fmt(r.get("auc_uci_test")), fmt(r.get("auc_own_data_frozen")), cv,
                         fmt(r.get("size_kb_float32"), 0)])

done = 0
for slide in prs.slides:
    for sh in list(slide.shapes):
        if sh.name in IMAGES:
            img = roc / IMAGES[sh.name]
            if not img.exists():
                continue
            pic = slide.shapes.add_picture(str(img), sh.left, sh.top, height=sh.height)
            if pic.width > sh.width:
                ratio = sh.width / pic.width
                pic.width, pic.height = sh.width, int(pic.height * ratio)
            sh._element.getparent().remove(sh._element)
            done += 1
        elif sh.name == "AUC_TABLE" and auc_vals:
            for r, v in enumerate(auc_vals, start=1):
                set_cell(sh.table, r, 1, v)
            done += 1
        elif sh.name == "COMPARE_TABLE" and cmp_rows:
            for r, vals in enumerate(cmp_rows, start=1):
                for col, v in enumerate(vals, start=1):
                    set_cell(sh.table, r, col, v)
            done += 1

out = deck.with_name(deck.stem + "_with_roc.pptx")
prs.save(str(out))
if auc_vals: print("roc_auc.py AUCs:", auc_vals)
if cmp_rows: print("4-method table:", cmp_rows)
print(f"updated {done} placeholders -> {out}")