"""Rebuild video labels from saved original render frames; physics is unchanged."""
import json
import numpy as np
import imageio.v2 as imageio
from PIL import Image
from .record import overlay
from .config import OUT,FPS

def main():
    folder=OUT/'demos'
    for report in json.loads((folder/'demo_results.json').read_text())['episodes']:
        seed=report['seed'];reader=imageio.get_reader(folder/f'raw_{seed}.mp4');slow=[]
        with imageio.get_writer(folder/f'Kobe_pickup_throw_cup_{seed}.mp4',fps=FPS,codec='libx264',quality=8,macro_block_size=1) as writer:
            for i,rgb in enumerate(reader):
                frame=overlay(rgb,i,seed,report);writer.append_data(frame)
                if i in (210,430,468,480,501,705):Image.fromarray(frame).save(folder/f'seed_{seed}_frame_{i}.png')
                if 7.25<=(i+1)/FPS<=8.65:slow.append((i,rgb))
            for i,rgb in slow:
                frame=overlay(rgb,i,seed,report,slow=True)
                for _ in range(4):writer.append_data(frame)
        reader.close()
    print('COMPOSE_COMPLETE')
if __name__=='__main__':main()
