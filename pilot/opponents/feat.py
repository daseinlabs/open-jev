import sys,json,av,torch,numpy as np
from transformers import AutoModel,AutoProcessor,VideoMAEModel,AutoImageProcessor
torch.set_num_threads(1); k,n=int(sys.argv[1]),int(sys.argv[2]); W='/tmp/work/'
A=json.load(open(W+'opp.json')); rows=([r for r in A if 'q' in r]+[r for r in A if r['part']=='sim' and int(r['id'][-3:])<150])[k::n]
vm=VideoMAEModel.from_pretrained(W+'m/vm').eval(); vp=AutoImageProcessor.from_pretrained(W+'m/vm')
dm=AutoModel.from_pretrained(W+'m/dino').eval(); dp=AutoImageProcessor.from_pretrained(W+'m/dino')
sm=AutoModel.from_pretrained(W+'m/sig').eval(); sp=AutoProcessor.from_pretrained(W+'m/sig')
if len(sys.argv)>3: sys.exit()
def t(o): return o if torch.is_tensor(o) else o.pooler_output
out={}
with torch.inference_mode():
    for r in rows:
        with av.open(W+'vid/'+r['id']+'.mp4') as c: fr=[f.to_ndarray(format='rgb24') for f in c.decode(video=0)]
        fr=[fr[min(len(fr)-1,int((i+.5)*len(fr)/16))] for i in range(16)]
        # squash, not centre-crop, so the arm stays in view
        kw=dict(size={'height':224,'width':224},do_center_crop=False,return_tensors='pt')
        h=vm(pixel_values=vp(fr,**kw)['pixel_values'].reshape(1,16,3,224,224)).last_hidden_state[0].reshape(8,196,768).mean(1)
        d=dm(pixel_values=dp(fr,**kw)['pixel_values']).last_hidden_state[:,0]
        s=torch.zeros(1) if 'q' not in r else t(sm.get_image_features(**sp(images=fr,return_tensors='pt')))
        out[r['id']+'|vm'],out[r['id']+'|dino'],out[r['id']+'|sig']=[x.numpy().astype('f4') for x in(h,d,s)]
        if 'q' in r:
            g=r['q'].split('"')[1]
            tx=[f'a robot arm successfully completes the task: {g}',f'a robot arm fails at the task: {g}']
            out[r['id']+'|txt']=t(sm.get_text_features(**sp(text=[x.lower() for x in tx],padding='max_length',max_length=64,return_tensors='pt'))).numpy()
        np.savez(W+f'part{k}.npz',**out)
        if len(out)%40==0: print(len(out),flush=True)
np.savez(W+f'feat{k}.npz',**out)
