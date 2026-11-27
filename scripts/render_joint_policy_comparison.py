"""Three-panel offline QA video renderer with explicit policy fields and titles."""
from pathlib import Path
import subprocess
import cv2
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
NAMES={11:'L shoulder',12:'R shoulder',13:'L elbow',14:'R elbow',15:'L wrist',16:'R wrist'}


def render(spec,frames,labels,dest,indices,fields,titles):
    assert len(fields)==len(titles)==2
    dest.mkdir(parents=True,exist_ok=False);cap=cv2.VideoCapture(str(ROOT/spec['path']));crop=spec['preview_crop'];scale=min(384/(crop[2]-crop[0]),400/(crop[3]-crop[1]));ox=(400-(crop[2]-crop[0])*scale)/2
    def pt(xy):return (ox+(xy[0]-crop[0])*scale,32+(xy[1]-crop[1])*scale)
    proc=subprocess.Popen(['ffmpeg','-v','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1200x560','-r',str(spec['video']['fps']),'-i','pipe:0','-an','-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(dest/'comparison.mp4')],stdin=subprocess.PIPE)
    try:
        for i,f in enumerate(frames):
            ok,im=cap.read();assert ok and abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-f['t'])<.0011
            raw=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).crop(crop);raw=raw.resize((round(raw.width*scale),round(raw.height*scale)))
            sheet=Image.new('RGB',(1200,560),'#18242d')
            for col,label in enumerate(['Raw / human reference']+list(titles)):
                panel=Image.new('RGB',(400,560),'#18242d');panel.paste(raw,(round(ox),32));draw=ImageDraw.Draw(panel);draw.text((8,8),label,fill='white')
                if col:
                    mask=f[fields[col-1]];color='#e8b762' if col==1 else '#64d1b0'
                    def joint(j):return pt([f['landmarks'][j][0]*spec['video']['width'],f['landmarks'][j][1]*spec['video']['height']])
                    for a,b in [(11,12),(11,13),(13,15),(12,14),(14,16)]:
                        if all(mask[str(j)]['review_available'] for j in (a,b)):draw.line([joint(a),joint(b)],fill=color,width=2)
                    for n,j in enumerate(NAMES):
                        r=mask[str(j)]
                        if r['review_available']:
                            x,y=joint(j);draw.ellipse((x-3,y-3,x+3,y+3),outline='white');draw.text((x+5,y-8),str(j),fill=color)
                        draw.text((8+n%2*196,460+n//2*24),NAMES[j]+': '+('shown' if r['review_available'] else 'hidden'),fill=color if r['review_available'] else '#b9bec3')
                else:
                    refs=labels.get(i,[])
                    for n,r in enumerate(refs):
                        draw.text((8+n%2*196,460+n//2*24),NAMES[r['joint']]+': '+r['human_status'],fill='white')
                        if r['human_status']=='visible':
                            x,y=pt(r['human_xy']);draw.line([(x-4,y),(x+4,y)],fill='#ff7fbc',width=2);draw.line([(x,y-4),(x,y+4)],fill='#ff7fbc',width=2)
                    if not refs:draw.text((8,468),'No human annotation on this frame',fill='#b9bec3')
                draw.text((8,438),f'#{i} | clip {f["t"]:.3f}s | source {spec["source_start"]+f["t"]:.3f}s',fill='white');sheet.paste(panel,(col*400,0))
            proc.stdin.write(np.array(sheet).tobytes())
            if i in indices:sheet.save(dest/f'frame-{i:03d}.jpg',quality=94)
        assert not cap.read()[0]
    finally:cap.release();proc.stdin.close()
    assert proc.wait()==0
    cap=cv2.VideoCapture(str(dest/'comparison.mp4'));count=0;fps=cap.get(cv2.CAP_PROP_FPS)
    while cap.read()[0]:count+=1
    cap.release();assert count==len(frames) and abs(fps-spec['video']['fps'])<.001
    return dict(decoded_frames=count,fps=fps,selected_frames=sorted(indices),fields=fields,titles=titles)
