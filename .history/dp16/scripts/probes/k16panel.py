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
def probe(args):
 m,n,ch,order=args
 opt=dict(cfg,k16_native=85,frames_per_dp=48,operand_group_rows=m,operand_group_columns=n,group_order=order)
 if ch: opt.update(chain_length=8,chain_interleave=ch)
 r=run(str(archive/"build/model/cmodel/mma_study"),('X',16,256,opt))
 s=r['stats']
 print(m,n,ch,order,round(3*int(s['measure_useful_products'])/int(s['measure_cycles']),2),r['details'][0]['p99'],s['private_data_bytes'],flush=True)
with ThreadPoolExecutor(6) as pool:
 list(pool.map(probe,itertools.product((4,8),(4,8),(0,1,4),(3,5,6))))
