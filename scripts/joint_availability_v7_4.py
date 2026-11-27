"""Offline shoulder release from rear-view risk; V7.3 elbow evidence unchanged.

Seen-label development heuristic. Agreement of pose models is not proof of
physical visibility. No frame IDs, clip IDs, human labels or coordinate edits.
"""
from copy import deepcopy
import numpy as np
from scripts.joint_availability_v6 import RULES as V6
from scripts.joint_availability_v7 import RULES as V7,geometry,gate
from scripts.joint_availability_v7_3 import evidence_sequence as evidence_v73
from scripts.joint_review_stability_v7_1 import stable_review

RULES=dict(policy='joint-availability-v7.4',seed_spread_torso=V7['strong_spread_torso']/2,
    seed_agreement_torso=V7['strong_agreement_torso']/2,
    seed_reverse_torso=V7['strong_reverse_agreement_torso']/2,
    seed_depth_clearance_torso=V7['depth_margin_torso']/2,
    seed_frames=V7['fast_confirmation_frames'],seed_seconds=V7['fast_confirmation_seconds'],
    exit_depth_excess_torso=V7['depth_margin_torso'],
    seed_policy='Two consecutive strict image observations with projected span greater than inferred depth in both trackers.',
    hold_policy='Strong image agreement and neither tracker exceeding depth-risk margin; no hard failures waived.',
    gate='Inherited V7 gate; seed observations are confirmation frames, never backfilled.',
    display_filter='Frozen V7.1 minimum display-run filter',
    coordinate_updates=False,measurement_approved=False,uses_future_context=True,
    scope='Seen-video/seen-label offline development, not calibrated physical visibility.')


def release_rear_shoulders(evidence,frames,reverse,width,height,crop_width_px):
    out=deepcopy(evidence);active={11:False,12:False};seeds={11:[],12:[]};events=[]
    for i,(f,ev) in enumerate(zip(frames,out)):
        geo=geometry(f,reverse[i],width,height,crop_width_px)
        gap=i>0 and f['t']-frames[i-1]['t']>V7['max_gap_seconds']+1e-5
        for j in (11,12):
            r=ev[str(j)];c=r['checks'];risk='rear_view_far_shoulder_risk' in r['reasons']
            sole_risk=risk and set(r['reasons'])=={'rear_view_far_shoulder_risk'}
            strong=False;seed=False;hold=False
            if geo and sole_risk:
                p,b,xy,bxy,torso,zscale=geo
                reverse_error=float(np.linalg.norm(xy[j]-bxy[j])/torso)
                excess=c.get('shoulder_depth_excess_torso',[])
                strong=(min(p[j,3],b[j,3])>=V6['confidence'] and c.get('min_peak',0)>=V7['strong_peak'] and
                    c.get('spread_torso',float('inf'))<=V7['strong_spread_torso'] and
                    c.get('baseline_agreement_torso',float('inf'))<=V7['strong_agreement_torso'] and
                    reverse_error<=V7['strong_reverse_agreement_torso'])
                hold=bool(strong and len(excess)==2 and max(excess)<=RULES['exit_depth_excess_torso'])
                seed=bool(hold and max(excess)<-RULES['seed_depth_clearance_torso'] and
                    c['spread_torso']<=RULES['seed_spread_torso'] and
                    c['baseline_agreement_torso']<=RULES['seed_agreement_torso'] and reverse_error<=RULES['seed_reverse_torso'])
                c['rear_release_reverse_agreement_torso']=reverse_error
            was=active[j]
            if gap or not hold:active[j]=False;seeds[j]=[]
            if not active[j]:
                if not seed:seeds[j]=[]
                elif not gap:seeds[j].append(i)
                confirmed=(len(seeds[j])>=RULES['seed_frames'] and f['t']-frames[seeds[j][0]]['t']>=RULES['seed_seconds']-1e-5)
                if confirmed:active[j]=True
            allow=bool(not gap and sole_risk and (active[j] or seed))
            if allow:
                r['reasons'].remove('rear_view_far_shoulder_risk');r['evidence_supported']=True
                r['strong_exterior_evidence']=True
                r['evidence_adjustments'].append('rear_risk_released_by_strong_image_and_projected_span_evidence')
            c.update(rear_release_seed=seed,rear_release_hold=hold,rear_release_confirmed=active[j],rear_release_evidence_allowed=allow)
            if active[j]!=was:events.append(dict(index=i,joint=j,event='rear_image_release_enter' if active[j] else 'rear_image_release_exit'))
    return out,events


def annotate(frames,variants,quality,reverse,width,height,crop_width_px):
    original,risks=evidence_v73(frames,variants,quality,reverse,width,height,crop_width_px)
    evidence,releases=release_rear_shoulders(original,frames,reverse,width,height,crop_width_px)
    rows,gate_events,removed=gate(evidence,[f['t'] for f in frames])
    adapted=deepcopy(frames)
    for f,row in zip(adapted,rows):
        for j,r in row.items():r['review_xy']=f['landmarks'][int(j)][:2] if r['review_available'] else None
        f['joint_availability_v7']=row
    filtered,display_removed=stable_review(adapted);out=deepcopy(frames)
    for f,row,ff in zip(out,rows,filtered):
        f['joint_availability_v7_4']=row;f['joint_review_v7_4']=ff['joint_review_v7_1']
    return out,dict(risk_events=risks,release_events=releases,gate_events=gate_events,
        removed_weak_runs=removed,removed_display_runs=display_removed)
