import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

## VIASH START
par = {
    "input_train": "resources_test/task_label_projection/cxg_immune_cell_atlas/train.h5ad",
    "input_test": "resources_test/task_label_projection/cxg_immune_cell_atlas/test.h5ad",
    "output": "output.h5ad",
}
meta = {
    "name": "wave0_inductive_smoke",
}
## VIASH END

print("Load input data", flush=True)
input_train = ad.read_h5ad(par["input_train"])
input_test = ad.read_h5ad(par["input_test"])

# Strict reference-only feature mask (zero query statistics)
if "hvg" in input_train.var.columns:
    hvg_mask = input_train.var["hvg"].to_numpy(dtype=bool)
else:
    hvg_mask = np.ones(input_train.n_vars, dtype=bool)

X_tr = input_train.layers["normalized"][:, hvg_mask]
X_te = input_test.layers["normalized"][:, hvg_mask]
if not sp.issparse(X_tr):
    X_tr = sp.csr_matrix(X_tr)
if not sp.issparse(X_te):
    X_te = sp.csr_matrix(X_te)

# Pure cell-wise L2 normalization (strictly independent per cell -> zero query leakage!)
X_tr = normalize(X_tr.astype(np.float32), norm="l2", axis=1)
X_te = normalize(X_te.astype(np.float32), norm="l2", axis=1)
y_tr = input_train.obs["label"].astype(str).to_numpy()

print("Fit reference-only regularized LR", flush=True)
clf = LogisticRegression(C=5.0, max_iter=500, random_state=0)
clf.fit(X_tr, y_tr)

print("Predict test cells inductively", flush=True)
label_pred = clf.predict(X_te)

output = ad.AnnData(
    obs=pd.DataFrame({"label_pred": label_pred}, index=input_test.obs.index),
    uns={
        "method_id": meta["name"],
        "dataset_id": input_test.uns["dataset_id"],
        "normalization_id": input_test.uns["normalization_id"],
    },
)

print("Write output AnnData", flush=True)
output.write_h5ad(par["output"], compression="gzip")
