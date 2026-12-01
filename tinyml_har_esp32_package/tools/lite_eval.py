"""INT8 TFLite eval without TensorFlow (uses ai-edge-litert). usage: python lite_eval.py model.tflite norm_dir win1.npz ..."""
import sys, numpy as np, pandas as pd
from ai_edge_litert.interpreter import Interpreter
C = ["WALKING","UPSTAIRS","DOWNSTAIRS","SITTING","STANDING","LAYING"]
tfl, nd, files = sys.argv[1], sys.argv[2], sys.argv[3:]
mean, std = np.load(f"{nd}/norm_mean.npy"), np.load(f"{nd}/norm_std.npy")
it = Interpreter(model_path=tfl); it.allocate_tensors()
i, o = it.get_input_details()[0], it.get_output_details()[0]
print("input", i["shape"], i["dtype"].__name__, i["quantization"], "| output", o["shape"], o["quantization"])
try: print("ops:", sorted({d["op_name"] for d in it._get_ops_details()}))
except Exception as e: print("ops n/a", e)
s, zp = i["quantization"]
for f in files:
    d = np.load(f, allow_pickle=True); X, y = d["X"].astype("float32"), d["y"]
    p = []
    for w in (X-mean)/std:
        it.set_tensor(i["index"], np.clip(np.round(w/s+zp),-128,127).astype(np.int8)[None]); it.invoke()
        p.append(int(it.get_tensor(o["index"]).argmax()))
    p = np.array(p)
    print(f"\n== {f.split('/')[-1]}: INT8 acc {np.mean(p==y):.3f} on {len(y)} windows")
    print(pd.crosstab(pd.Series([C[k] for k in y],name="true"), pd.Series([C[k] for k in p],name="pred")))
