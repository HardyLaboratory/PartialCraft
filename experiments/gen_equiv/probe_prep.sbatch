#!/bin/bash
#SBATCH --job-name=bc_probe
#SBATCH --partition=regular
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
set -uo pipefail
EXP=${BC_EXP_DIR:?set BC_EXP_DIR to the experiment working directory}
SIF=${BC_SIF:?set BC_SIF to the bindcraft-partial.sif image}
AF2=${BC_AF2_PARAMS:?set BC_AF2_PARAMS to the AlphaFold2 parameter directory}
d="$EXP/probe"; rm -rf "$d"; mkdir -p "$d/tmp"; cp "$EXP/5o45_pd-l1.pdb" "$d/"
apptainer exec --bind "$AF2":/af2params --bind "$EXP" \
  --env JAX_PLATFORMS=cpu --env XDG_CACHE_HOME="$d/tmp" --env MPLCONFIGDIR="$d/tmp" \
  "$SIF" bash -lc "cd '$d' && python - <<'PY'
import os, numpy as np, hashlib
from colabdesign import mk_afdesign_model, clear_mem
def summ(d, pfx=''):
    out={}
    for k,v in (d.items() if isinstance(d,dict) else []):
        key=pfx+str(k)
        if isinstance(v,dict): out.update(summ(v,key+'.'))
        else:
            try:
                a=np.asarray(v); out[key]=(tuple(a.shape), hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()[:10])
            except Exception as e: out[key]=('ERR',str(e)[:30])
    return out
def build(extra):
    clear_mem()
    m=mk_afdesign_model(protocol='binder',debug=False,data_dir='/af2params',use_multimer=True,num_recycles=1,best_metric='loss')
    m.prep_inputs(pdb_filename='5o45_pd-l1.pdb',chain='A',binder_len=70,hotspot='A56,A115,A123',seed=42,rm_aa=None,rm_target_seq=False,rm_target_sc=False,**extra)
    return m
print('building ORIGINAL-style (no rm_binder/mode)...'); mA=build({})
print('building REFACTORED-style (rm_binder_seq=None,rm_binder_sc=None,mode=None)...'); mB=build({'rm_binder_seq':None,'rm_binder_sc':None,'mode':None})
for attr in ['_params','_inputs']:
    if not (hasattr(mA,attr) and hasattr(mB,attr)): print(attr,'(absent)'); continue
    a=summ(getattr(mA,attr)); b=summ(getattr(mB,attr))
    diffs=sorted(set(a)|set(b)); diffs=[k for k in diffs if a.get(k)!=b.get(k)]
    print(f'=== {attr}: {\"IDENTICAL\" if not diffs else str(len(diffs))+\" DIFFERING keys\"} ===')
    for k in diffs[:50]: print('   ',k,'| orig',a.get(k),'| ref',b.get(k))
PY"
echo "exit=$?"
