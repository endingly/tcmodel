from ast import literal_eval
import sys
from pathlib import Path
archive = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(archive.parent/"deprecated/scripts"))
from study_fp16_phase4k import F
from common.measurement import run
cfg={k:v for k,v in F.items() if k not in ('short_entries','short_group_rows','feedback_latency','feedback_forward','state_slots')}
cfg.update(dp=16,k16_carry_first=0,frame_admission='group',final_ports=2)
cfg.update(literal_eval(sys.argv[1]))
r=run(str(archive/"build/model/cmodel/mma_study"),('X',16, int(sys.argv[2]) if len(sys.argv)>2 else 16,cfg))
s=r['stats']
print({k:v for k,v in s.items() if k in ['dp_latency','measure_cycles','measure_useful_products','measure_gflops','peak_frames','private_data_bytes','estimated_private_control_bits','operand_panel_count','a_read_words','b_read_words','cpa_issued'] or ('stall' in k and v!='0')},r['details'])
