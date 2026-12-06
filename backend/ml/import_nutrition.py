"""Map official FDC CSV records to project labels using an explicit mapping CSV."""
import argparse, csv
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument('--fdc-dir',type=Path,required=True); p.add_argument('--mapping',type=Path,required=True); p.add_argument('--output',type=Path,required=True); args=p.parse_args()
    with args.mapping.open(encoding='utf-8',newline='') as f: mapping=list(csv.DictReader(f))
    wanted={r['fdc_id'] for r in mapping}; values={k:{} for k in wanted}; nutrient_ids={'1008':'kcal','1003':'protein_g','1005':'carbs_g','1004':'fat_g'}
    with (args.fdc_dir/'food_nutrient.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r['fdc_id'] in wanted and r['nutrient_id'] in nutrient_ids and r['amount']!='': values[r['fdc_id']][nutrient_ids[r['nutrient_id']]]=float(r['amount'])
    fields=['id','name','kcal','protein_g','carbs_g','fat_g','serving_g','source']; rows=[]
    for m in mapping:
        v=values[m['fdc_id']]
        if len(v)!=4: raise ValueError(f"Incomplete standard nutrients for FDC ID {m['fdc_id']}; choose another record")
        rows.append({'id':m['id'],'name':m['name'],**v,'serving_g':float(m['serving_g']),'source':f"USDA FDC {m['fdc_id']}"})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)

if __name__=='__main__': main()
