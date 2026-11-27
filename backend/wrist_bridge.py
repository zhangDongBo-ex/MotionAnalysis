"""Short offline wrist exit estimates, explicitly NOT new pose observations."""
from copy import deepcopy
import numpy as np
from .quality import point

BRIDGE_RULES = {'policy':'wrist-exit-estimate-v2','max_anchor_span_seconds':.05,
                'max_neighbor_seconds':.025,'min_separation_torso':.45,
                'max_anchor_speed_torso_per_second':20.,'max_forearm_torso':1.2}


def bridge_wrist_exits(frames,width,height,hand):
    if hand not in ('left','right'):raise ValueError('Unknown hand')
    if width<=0 or height<=0:raise ValueError('Positive dimensions required')
    if any(b['t']<=a['t'] for a,b in zip(frames,frames[1:])):
        raise ValueError('Strictly increasing timestamps required')
    wrist=16 if hand=='right' else 15;elbow=wrist-2
    out=deepcopy(frames)

    def valid(i):
        f=frames[i]
        ids=(11,12,23,24,15,16,elbow)
        pts={j:point(f,j,width,height) for j in ids}
        if f.get('quality',{}).get('excluded') or any(p is None for p in pts.values()):return None
        torso=float(np.linalg.norm((pts[11]+pts[12]-pts[23]-pts[24])/2))
        return (pts,torso) if torso>=10 else None

    for start in range(1,len(frames)-1):
        f=frames[start]
        if not frames[start-1].get('wrist_refinement',{}).get('applied'):continue
        if f.get('wrist_refinement',{}).get('reason')!='hands_too_close':continue
        first=valid(start-1)
        if first is None:continue
        end=start
        reason='no_short_reacquisition'
        while end<len(frames):
            if (frames[end]['t']-frames[start-1]['t']>BRIDGE_RULES['max_anchor_span_seconds']+1e-5
                    or frames[end]['t']-frames[end-1]['t']>BRIDGE_RULES['max_neighbor_seconds']):break
            current=valid(end)
            if current is None:break
            pts,torso=current
            gap=np.linalg.norm(pts[15]-pts[16])/torso
            if gap>=BRIDGE_RULES['min_separation_torso'] and end>start:
                if frames[end].get('wrist_refinement',{}).get('applied'):break
                duration=frames[end]['t']-frames[start-1]['t']
                a,b=first[0][wrist],pts[wrist]
                speed=np.linalg.norm(b-a)/(duration*min(first[1],torso))
                estimates=[]
                for j in range(start,end):
                    u=(frames[j]['t']-frames[start-1]['t'])/duration
                    q=a+(b-a)*u;body=valid(j)
                    if np.linalg.norm(q-body[0][elbow])/body[1]>BRIDGE_RULES['max_forearm_torso']:break
                    estimates.append((j,q,u))
                if speed>BRIDGE_RULES['max_anchor_speed_torso_per_second'] or len(estimates)!=end-start:
                    reason='unsafe_bridge_geometry';break
                for j,q,u in estimates:
                    original=deepcopy(frames[j]['landmarks'][wrist])
                    out[j]['landmarks'][wrist][:2]=(q/[width,height]).tolist()
                    out[j]['landmarks'][wrist][3]=min(original[3],frames[start-1]['landmarks'][wrist][3],frames[end]['landmarks'][wrist][3])
                    out[j]['wrist_bridge']={'policy':BRIDGE_RULES['policy'],'estimated':True,
                        'identity_uncertain':True,'joint':wrist,'reason':'short_temporal_estimate',
                        'anchor_times':[frames[start-1]['t'],frames[end]['t']],
                        'weight':u,'original_landmark':original,
                        'notice':'Pose anchors are candidates, not verified identities. Exclude angle/wrist-height measurements.'}
                reason='estimated';break
            end+=1
        if reason!='estimated':
            out[start]['wrist_bridge']={'policy':BRIDGE_RULES['policy'],'estimated':False,
                'identity_uncertain':True,'joint':wrist,'reason':reason}
    return out
