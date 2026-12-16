import sys
from pathlib import Path
archive = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(archive.parent/"deprecated/scripts"))
from study_fp16_phase4k import F
from common.measurement import run
cfg={k:v for k,v in F.items() if k not in ('short_entries','short_group_rows','feedback_latency','feedback_forward','state_slots')}
cfg.update(dp=16,k16_carry_first=0,frame_admission='group',final_ports=2)
from concurrent.futures import ThreadPoolExecutor
import itertools
def study(args):
 st,frames,contexts,order=args
 opt=dict(cfg,**{st:85},frames_per_dp=frames,contexts=contexts,group_order=order)
 r=run(str(archive/"build/model/cmodel/mma_study"),('X',16,192,opt))
 s=r['stats']
 print(round(3*int(s['measure_useful_products'])/int(s['measure_cycles']),2),st,frames,contexts,order,r['details'][0]['p99'],flush=True)
with ThreadPoolExecutor(9) as p:
 list(p.map(study,itertools.product(('k16_native','k16_pair'),(40,48),(7,8),range(7))))
