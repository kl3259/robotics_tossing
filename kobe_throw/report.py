import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image,ImageDraw,ImageFont
from .config import OUT,FPS,config

def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def main():
    train=read(OUT/'training.json');test=read(OUT/'test.json');demos=read(OUT/'demos/demo_results.json');verify=read(OUT/'verification.json')
    assert verify['passed'];r=demos['episodes'][0];seed=r['seed'];d=np.load(OUT/f'demos/episode_{seed}.npz')
    lo=round(r['flight_start_s']*FPS)-1;hi=lo+round(r['flight_duration_s']*FPS);ball=d['ball'][:,0]
    fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    ax[0].plot([x['iteration']+1 for x in train],[x['success_count']/96*100 for x in train],marker='o',color='#128390')
    ax[0].set(xlabel='CEM iteration (96 varying candidates)',ylabel='Population success (%)',title='Physical trajectory-parameter search',ylim=(0,100));ax[0].grid(alpha=.2)
    ax[1].plot(ball[lo:hi,0],ball[lo:hi,2],'.-',color='#d48a23',label='Continuous contact-free flight')
    ax[1].add_patch(Rectangle((.52-.075,0),.15,.10,color='#29a5be',alpha=.5));ax[1].scatter([ball[-1,0]],[ball[-1,2]],color='#d48a23',s=50,label='Final ball in cup')
    ax[1].set(xlabel='World X (m)',ylabel='Height Z (m)',title='Recorded success: X-Z projection',xlim=(-.1,.65),ylim=(0,.65));ax[1].grid(alpha=.2);ax[1].legend(fontsize=8,loc='lower left')
    fig.savefig(OUT/'search_and_flight.png',dpi=160);plt.close(fig)
    sheet=Image.new('RGB',(1280,780),'#0e1825');draw=ImageDraw.Draw(sheet);f=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',21)
    labels=['抓起并稳定持球','Kobe 参考动作准备段','松爪后自由飞行','球入杯并稳定保持']
    for n,(i,label) in enumerate(zip((210,430,480,705),labels)):
        x=(n%2)*640;y=(n//2)*390
        im=Image.open(OUT/f'demos/seed_{seed}_frame_{i}.png').resize((640,360));sheet.paste(im,(x,y+30));draw.text((x+12,y+2),label,font=f,fill='white')
    sheet.save(OUT/'success_storyboard.png')
    result={'task':'Physical pickup, retimed Kobe right-arm throw, distant cup retention','config':config(),
        'optimization':{'method':'CEM','iterations':len(train),'episodes':len(train)*96,'elapsed_seconds':train[-1]['elapsed_seconds'],'best':read(OUT/'best.json')},
        'test':test,'demos':demos,'verification':verify,'scope':'simulation only; fixed-IK grasp and retimed Kobe trajectory; no new PPO network in this stage'}
    (OUT/'RESULTS.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'test_success':test['success_count'],'attempts':test['attempts'],'demo_success':r['success'],'flight_m':r['flight_travel_m']},indent=2))
if __name__=='__main__':main()
