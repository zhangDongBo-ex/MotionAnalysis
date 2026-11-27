"""Offline, conservative 2D wrist identity repair after elbow refinement.

Only reciprocal, abrupt wrist exchanges start a repair. Coordinates come from
the opposite wrist in the SAME frame, never labels, extrapolation or smoothing.
Stop at hand overlap: continuity alone cannot identify crossing/occluded hands.
"""
from copy import deepcopy
import numpy as np
from .quality import point


WRIST_RULES = {
    'policy': 'reciprocal-wrists-v1',
    'start_confidence': .8,
    'min_separation_torso': .45,
    'min_direct_step_torso': .5,
    'max_cross_step_torso': .45,
    'start_cost_ratio': .35,
    'continue_cost_ratio': .7,
    'max_neighbor_seconds': .05,
    'max_repair_seconds': .15,
}


def refine_wrist_identity(frames, width, height):
    """Return a copy retaining every non-wrist landmark and elbow audit exactly.

    Both wrists exchange XY as one association decision. Their original Z stays
    unchanged; confidence is capped by both source wrists. Not a 3D reconstruction.
    Existing measurement/quality fields must be recomputed by the caller.
    """
    if width <= 0 or height <= 0:
        raise ValueError('Positive dimensions required')
    if any(b['t'] <= a['t'] for a,b in zip(frames, frames[1:])):
        raise ValueError('Strictly increasing timestamps required')
    result=deepcopy(frames)
    previous=None
    active_since=None
    for source,out in zip(frames,result):
        audit={'applied':False,'policy':WRIST_RULES['policy'],'reason':'unavailable'}
        out['wrist_refinement']=audit
        wrists=[point(source,j,width,height) for j in (15,16)]
        core=[point(source,j,width,height) for j in (11,12,23,24)]
        if source.get('quality',{}).get('excluded') or any(p is None for p in wrists+core):
            audit['reason']='quality_or_visibility_rejected'
            previous=None;active_since=None
            continue
        torso=float(np.linalg.norm((core[0]+core[1]-core[2]-core[3])/2))
        if torso<10:
            audit['reason']='small_torso';previous=None;active_since=None
            continue
        current=np.array(wrists)
        confidence=min(source['landmarks'][j][3] for j in (15,16))
        gap=float(np.linalg.norm(current[0]-current[1]))/torso
        mapped=current
        if previous is None:
            audit['reason']='initializing'
        elif source['t']-previous['t'] > WRIST_RULES['max_neighbor_seconds']:
            audit['reason']='time_gap';active_since=None
        elif min(gap,previous['gap']) < WRIST_RULES['min_separation_torso']:
            audit['reason']='hands_too_close';active_since=None
        else:
            direct=np.linalg.norm(current-previous['xy'],axis=1)/torso
            crossed=np.linalg.norm(current[::-1]-previous['xy'],axis=1)/torso
            ratio=float(crossed.sum()/max(direct.sum(),1e-12))
            audit.update(direct_steps_torso=direct.tolist(),cross_steps_torso=crossed.tolist(),cost_ratio=ratio)
            cross_supported=max(crossed)<=WRIST_RULES['max_cross_step_torso']
            if active_since is None:
                apply=(min(confidence,previous['confidence'])>=WRIST_RULES['start_confidence']
                       and min(direct)>=WRIST_RULES['min_direct_step_torso']
                       and ratio<=WRIST_RULES['start_cost_ratio'] and cross_supported)
                audit['reason']='reciprocal_exchange' if apply else 'no_reciprocal_exchange'
                if apply:active_since=source['t']
            else:
                apply=(source['t']-active_since<=WRIST_RULES['max_repair_seconds']
                       and ratio<=WRIST_RULES['continue_cost_ratio'] and cross_supported)
                audit['reason']='continued_exchange' if apply else 'association_support_ended'
                if not apply:active_since=None
            if apply:
                mapped=current[::-1]
                for target,origin in ((15,16),(16,15)):
                    out['landmarks'][target][:2]=deepcopy(source['landmarks'][origin][:2])
                    out['landmarks'][target][3]=confidence
                audit.update(applied=True,xy_sources={'15':16,'16':15},confidence_cap=confidence)
        audit['separation_torso']=gap
        previous={'t':source['t'],'xy':mapped.copy(),'gap':gap,'confidence':confidence}
    return result
