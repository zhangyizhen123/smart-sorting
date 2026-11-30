import sys,json,pathlib
sys.path.insert(0,'/home/user/smart-sorting/vision/scripts')
import make_focused_dataset as mfd; mfd.verify_dataset=lambda r: None
import evaluate_focused as ef
from pathlib import Path
U='/mnt/user-data/uploads/Smart_sorting/'
M={'sim_v1':U+'dataset/_peek/init/sim_v1_final.pt','ft_ep5':U+'runs/experiments/simreal_ft_ep5_v1/train/weights/best.pt',
'ft_final':U+'runs/experiments/simreal_ft_final_v1/train/weights/best.pt','ft_lowlr':U+'runs/experiments/simreal_ft_lowlr_v1/train/weights/best.pt',
'mix':U+'runs/experiments/simreal_mix_v1/train/weights/best.pt'}
S={'base':dict(iou=0.7,agnostic_nms=False),'agn':dict(iou=0.7,agnostic_nms=True),'agn05':dict(iou=0.5,agnostic_nms=True)}
out={}
for suite in ['s02','pilot']:
  for m,p in M.items():
    for s,kw in S.items():
      st=dict(imgsz=640,conf=0.25,device='cpu',retina_masks=True,**kw)
      recs,_=ef.predict_records(Path(p),Path(f'/tmp/claude-0/ev/{suite}.yaml'),{'s02':'test','pilot':'train'}[suite],st)
      r=ef.score_records(recs)
      emp=[x for x in recs if not x['truth_classes']]
      r['empty_alarm']=sum(1 for x in emp if x['predictions']); r['empty_n']=len(emp)
      out[f'{suite}|{m}|{s}']={k:r[k] for k in ['strict_instance_score','missed_instances','duplicate_detections','spurious_detections','whole_scene_accuracy','empty_alarm','empty_n','instance_count']}
      out[f'{suite}|{m}|{s}']['per_class_correct']={k:f"{v['clean_correct']}/{v['instances']}" for k,v in r['per_class'].items()}
      print(f'{suite}|{m}|{s}',json.dumps(out[f'{suite}|{m}|{s}'],ensure_ascii=False)[:260],flush=True)
json.dump(out,open('/tmp/claude-0/ev/results.json','w'),ensure_ascii=False,indent=1)
