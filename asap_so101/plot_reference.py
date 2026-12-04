"""Scientific skeletal comparison; approximate human directions are length-scaled."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from runtime import ROOT

def main():
    folder=ROOT/'assets/asap';d=np.load(folder/'kobe_so101_reference.npz',allow_pickle=False)
    fig=plt.figure(figsize=(14,4.5),layout='constrained')
    for i,t in enumerate((.5,1.5,2.5,3.5)):
        idx=round(t*60);p=d['reference_points'][idx]
        lengths=np.linalg.norm(np.diff(p,axis=0),axis=1)
        h=np.vstack([p[0],p[0]+np.cumsum(d['human_directions'][idx]*lengths[:,None],axis=0)])
        ax=fig.add_subplot(1,4,i+1,projection='3d')
        ax.plot(h[:,0],h[:,1],h[:,2],'o--',color='#9a6b43',lw=2,label='Human directions (scaled)')
        ax.plot(p[:,0],p[:,1],p[:,2],'o-',color='#127f9d',lw=3,label='SO101 reference')
        ax.set(xlim=(-.1,.4),ylim=(-.25,.25),zlim=(0,.55),title=f't = {t:.1f} s',xlabel='X (m)',ylabel='Y (m)',zlabel='Z (m)')
        ax.view_init(elev=19,azim=-132);ax.set_box_aspect((1,1,1.1))
        if i==0:ax.legend(loc='upper left',bbox_to_anchor=(-.1,-.05),fontsize=8)
    fig.suptitle('Official Kobe right-arm motion → constrained SO101 reference\nFixed torso; simplified bone axes; retimed to 4 s',fontsize=14)
    fig.savefig(folder/'reference_pose_comparison.png',dpi=150,bbox_inches='tight')
if __name__=='__main__':main()
