"""Record before/after policy-only playback in the target PhysX simulator."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
from runtime import launch,ROOT
from .config import OUT,FPS,SUCCESS_RMSE_DEG,SUCCESS_PEAK_DEG
from .policy import load
from .experiment import tracking,dump
from .retarget import axes
from kinematics import Kinematics

FONT='C:/Windows/Fonts/arial.ttf'
def font(n):return ImageFont.truetype(FONT,n)

def bone_panel(draw,reference,actual,box):
    k=Kinematics();p,_=axes(k,reference);a,_=axes(k,actual)
    # Isometric view; true kinematic link centers. Dashed/reference drawn grey.
    origin=np.array([box[0]+box[2]/2,box[1]+box[3]-14])
    def points(v):
        v=v-np.array([0.,0.,.04]);return [(int(origin[0]+(x-y)*250),int(origin[1]-(z-.25*(x+y))*200)) for x,y,z in v]
    for v,color,width in [(p,'#9ca6b6',5),(a,'#39d5b0',2)]:
        pts=points(v);draw.line(pts,fill=color,width=width)
        for x,y in pts:draw.ellipse((x-3,y-3,x+3,y+3),fill=color)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT);p.add_argument('--preview',action='store_true');p.add_argument('--seeds',type=int,nargs='+',default=[500000,500001,500002]);a=p.parse_args()
    directory=a.out/'demos';directory.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);app=launch(render=True)
    try:
        from .env import PoseEnv
        env=PoseEnv(1,True);env.set_domain('target');reports=[]
        if a.preview:
            policy,_=load(a.out/'pretrain_best.pt')
            def preview(t,rgb,q,reference):
                if t in (30,120,190):Image.fromarray(rgb).save(directory/f'preview_{t}.png')
            tracking(env,policy,[a.seeds[0]],video=preview)
            print('PREVIEW_COMPLETE',flush=True);return
        for seed in a.seeds:
            for stage in ('pretrain','finetune'):
                policy,_=load(a.out/f'{stage}_best.pt')
                with imageio.get_writer(directory/f'{stage}_{seed}.mp4',fps=30,codec='libx264',quality=8,macro_block_size=1) as writer:
                    def frame(t,rgb,q,reference):writer.append_data(rgb)
                    m,_,d=tracking(env,policy,[seed],keep=True,video=frame)
                np.savez_compressed(directory/f'{stage}_{seed}.npz',**d)
                reports.append(dict(seed=seed,stage=stage,**m));print('VIDEO',seed,stage,m,flush=True)
        dump(directory/'metrics.json',reports)
        with imageio.get_writer(directory/'ASAP_SO101_Kobe_comparison.mp4',fps=30,codec='libx264',quality=8,macro_block_size=1) as writer:
            for seed in a.seeds:
                old=imageio.get_reader(directory/f'pretrain_{seed}.mp4');new=imageio.get_reader(directory/f'finetune_{seed}.mp4')
                d=np.load(directory/f'finetune_{seed}.npz',allow_pickle=False)
                baseline=next(x for x in reports if x['seed']==seed and x['stage']=='pretrain')
                adapted=next(x for x in reports if x['seed']==seed and x['stage']=='finetune')
                for i,(b,c) in enumerate(zip(old,new)):
                    canvas=Image.new('RGB',(1280,720),'#0d1520');draw=ImageDraw.Draw(canvas)
                    canvas.paste(Image.fromarray(b).resize((640,480)),(0,90));canvas.paste(Image.fromarray(c).resize((640,480)),(640,90))
                    draw.text((24,13),'SO101 / Kobe right-arm motion / ASAP workflow',font=font(27),fill='white')
                    draw.text((24,52),f'Before adaptation   RMSE {baseline["mean_rmse_deg"]:.2f} deg',font=font(22),fill='#d1d7e1')
                    draw.text((665,52),f'After adaptation   RMSE {adapted["mean_rmse_deg"]:.2f} deg',font=font(22),fill='#39d5b0')
                    draw.text((24,588),'Synthetic target dynamics | fixed-base arm | no ball',font=font(21),fill='#e0e6ee')
                    draw.text((24,621),f'Seed {seed}   /   t = {i/30:.2f} s   /   60 Hz policy + 240 Hz physics',font=font(19),fill='#b0bdce')
                    draw.text((24,653),'Delta model used during fine-tuning only; removed for both target runs.',font=font(18),fill='#b0bdce')
                    draw.text((1000,584),'Reference / actual',font=font(18),fill='#b0bdce')
                    bone_panel(draw,d['reference'][i*2,0],d['q'][i*2+1,0],(1030,600,170,115))
                    draw.line((640,90,640,570),fill='#25364c',width=2)
                    writer.append_data(np.array(canvas))
                    if seed==a.seeds[0] and i in (15,60,95):canvas.save(directory/f'comparison_frame_{i}.png')
                old.close();new.close()
        print('VIDEO_COMPLETE',flush=True)
    finally:app.close(skip_cleanup=True)
if __name__=='__main__':main()
