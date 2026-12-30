# picks opponents' training clips: sim (all from RoboFAC training split) and the 40 real pilot clips; test = 96
import json,random,os
W='/tmp/work/'
s=[x['rfilename'] for x in json.load(open(W+'all.json'))['siblings'] if x['rfilename'].startswith('simulation_data') and x['rfilename'].endswith('mp4')]
base={p.rsplit('/',1)[1]:p for p in s}
det={}
for r in json.load(open(W+'tq.json')):
    a=r['conversations'][1]['value'].strip()
    if a in('Yes.','No.'): det[r['video'].rsplit('/',1)[1]]=a=='Yes.'
real={'PickCube','PullCube','PushCube','StackCube','PullCubeTool'}   # sim versions of the real tasks (+PegInsertionSide)
task=lambda p:(p.split('/')[2] if p.split('/')[1]=='success_data' else p.split('/')[1]).split('-')[0]
rng=random.Random(0); rows=[]
for ok in(True,False):
    c=[base[v] for v,y in sorted(det.items()) if y==ok and v in base and task(base[v]) in real]; rng.shuffle(c); print(ok,len(c))
    rows+=[{'id':'sim%d_%03d'%(ok,i),'part':'sim','y':ok,'url':'https://huggingface.co/datasets/MINT-SJTU/RoboFAC-dataset/resolve/main/'+p} for i,p in enumerate(c[:250])]
for r in map(json.loads,open('/home/user/open-jev/pilot/robot_yesno.jsonl')):
    rows.append({'id':r['qid'],'part':r['part'],'y':r['success'],'task':r['type'],'q':r['question'],'url':r['url']})
json.dump(rows,open(W+'opp.json','w')); print(len(rows))
