"""Require continued local image evidence until strict original entry confirms.

Seen-label development heuristic. Agreement of pose models is not proof of
physical visibility. No frame IDs, clip IDs, human labels or coordinate edits.
"""
from copy import deepcopy
import numpy as np
from scripts.joint_availability_v6 import RULES as V6
from scripts.joint_availability_v6 import JOINT_MAP
from scripts.joint_availability_v7 import RULES as V7,geometry,gate
from scripts.joint_availability_v7_3 import evidence_sequence as evidence_v73
from scripts.joint_review_stability_v7_1 import stable_review

RULES=dict(policy='joint-availability-v7.5.1-entry-candidate',seed_spread_torso=V7['strong_spread_torso']/2,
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
RULES.update(local_peak=V7['strong_peak'],local_pair_spread_torso=V7['strong_spread_torso']/2,
    local_agreement_torso=V7['strong_agreement_torso']/2,
    local_exit_max_excess_torso=2*V7['depth_margin_torso'],modes=['entry'],
    hypothesis='Tight same-frame upper-body pair may corroborate a less strict seed or a one-sided depth disagreement. Must be tested for false release.')
RULES.update(exit_extension_enabled=False,
    continuation='An image-driven entry must retain local support until two consecutive original strict seeds confirm; no new exit extension.')


def local_support(frame,observations,width,height,torso,j):
    if len(observations)!=2 or torso<=0:return False,{}
    points=[];scores=[];k=JOINT_MAP[j]
    for o in observations:
        p=np.asarray(o.get('keypoints'),float);s=np.asarray(o.get('scores'),float)
        if p.shape!=(133,2) or s.shape!=(133,) or not np.isfinite(p[k]).all() or not np.isfinite(s[k]):return False,{}
        if np.any(p[k]<0) or np.any(p[k]>=[width,height]):return False,{}
        points.append(p[k]);scores.append(float(s[k]))
    baseline=np.asarray(frame['landmarks'][j][:2])*[width,height]
    pair=float(np.linalg.norm(points[0]-points[1])/torso)
    agreement=max(float(np.linalg.norm(p-baseline)/torso) for p in points)
    supported=min(scores)>=RULES['local_peak'] and pair<=RULES['local_pair_spread_torso'] and agreement<=RULES['local_agreement_torso']
    return bool(supported),dict(local_min_peak=min(scores),local_pair_spread_torso=pair,local_baseline_agreement_torso=agreement,local_image_supported=bool(supported))


def release_rear_shoulders(evidence,frames,reverse,width,height,crop_width_px,local_variants,mode):
    if mode not in RULES['modes']:raise ValueError('Unknown candidate mode')
    times=[f['t'] for f in frames]
    if len(local_variants)!=2 or any([f['t'] for f in v]!=times for v in local_variants):raise ValueError('Exactly aligned two local image variants required')
    out=deepcopy(evidence);active={11:False,12:False};seeds={11:[],12:[]};events=[]
    image_driven={11:False,12:False};strict_seeds={11:[],12:[]}
    for i,(f,ev) in enumerate(zip(frames,out)):
        geo=geometry(f,reverse[i],width,height,crop_width_px)
        gap=i>0 and f['t']-frames[i-1]['t']>V7['max_gap_seconds']+1e-5
        for j in (11,12):
            r=ev[str(j)];c=r['checks'];risk='rear_view_far_shoulder_risk' in r['reasons']
            sole_risk=risk and set(r['reasons'])=={'rear_view_far_shoulder_risk'}
            strong=False;seed=False;hold=False;strict_seed=False;local=False
            if geo and sole_risk:
                p,b,xy,bxy,torso,zscale=geo
                reverse_error=float(np.linalg.norm(xy[j]-bxy[j])/torso)
                excess=c.get('shoulder_depth_excess_torso',[])
                strong=(min(p[j,3],b[j,3])>=V6['confidence'] and c.get('min_peak',0)>=V7['strong_peak'] and
                    c.get('spread_torso',float('inf'))<=V7['strong_spread_torso'] and
                    c.get('baseline_agreement_torso',float('inf'))<=V7['strong_agreement_torso'] and
                    reverse_error<=V7['strong_reverse_agreement_torso'])
                local,diagnostics=local_support(f,[v[i] for v in local_variants],width,height,torso,j)
                c.update(diagnostics)
                original_hold=bool(strong and len(excess)==2 and max(excess)<=RULES['exit_depth_excess_torso'])
                extended_hold=bool(mode in ('exit','both') and active[j] and local and strong and len(excess)==2 and
                    min(excess)<=RULES['exit_depth_excess_torso'] and max(excess)<=RULES['local_exit_max_excess_torso'])
                hold=original_hold or extended_hold
                seed=bool(hold and max(excess)<-RULES['seed_depth_clearance_torso'] and
                    (c['spread_torso']<=RULES['seed_spread_torso'] or (mode in ('entry','both') and local)) and
                    c['baseline_agreement_torso']<=RULES['seed_agreement_torso'] and reverse_error<=RULES['seed_reverse_torso'])
                c.update(local_exit_extension_used=extended_hold and not original_hold,local_entry_extension_used=bool(seed and c['spread_torso']>RULES['seed_spread_torso']))
                strict_seed=bool(seed and not c['local_entry_extension_used'])
                c['rear_release_reverse_agreement_torso']=reverse_error
            if gap or not strict_seed:strict_seeds[j]=[]
            if strict_seed and not gap:strict_seeds[j].append(i)
            strict_confirmed=(len(strict_seeds[j])>=RULES['seed_frames'] and f['t']-frames[strict_seeds[j][0]]['t']>=RULES['seed_seconds']-1e-5)
            if strict_confirmed:image_driven[j]=False
            if image_driven[j] and active[j] and not local:
                hold=False;seed=False
                c['local_continuation_failed']=True
            was=active[j]
            if gap or not hold:active[j]=False;seeds[j]=[];image_driven[j]=False
            if not active[j]:
                if not seed:seeds[j]=[];image_driven[j]=False
                elif not gap:
                    seeds[j].append(i)
                    if c.get('local_entry_extension_used'):image_driven[j]=True
                confirmed=(len(seeds[j])>=RULES['seed_frames'] and f['t']-frames[seeds[j][0]]['t']>=RULES['seed_seconds']-1e-5)
                if confirmed:active[j]=True
            allow=bool(not gap and sole_risk and (active[j] or seed))
            if allow:
                r['reasons'].remove('rear_view_far_shoulder_risk');r['evidence_supported']=True
                r['strong_exterior_evidence']=True
                r['evidence_adjustments'].append('rear_risk_released_by_strong_image_and_projected_span_evidence')
            c.update(rear_release_seed=seed,rear_release_hold=hold,rear_release_confirmed=active[j],rear_release_evidence_allowed=allow)
            c.update(local_continuation_required=image_driven[j],original_strict_seed_confirmed=bool(strict_confirmed))
            if active[j]!=was:events.append(dict(index=i,joint=j,event='rear_image_release_enter' if active[j] else 'rear_image_release_exit'))
    return out,events


def annotate(frames,variants,quality,reverse,width,height,crop_width_px,local_variants,mode):
    original,risks=evidence_v73(frames,variants,quality,reverse,width,height,crop_width_px)
    evidence,releases=release_rear_shoulders(original,frames,reverse,width,height,crop_width_px,local_variants,mode)
    rows,gate_events,removed=gate(evidence,[f['t'] for f in frames])
    adapted=deepcopy(frames)
    for f,row in zip(adapted,rows):
        for j,r in row.items():r['review_xy']=f['landmarks'][int(j)][:2] if r['review_available'] else None
        f['joint_availability_v7']=row
    filtered,display_removed=stable_review(adapted);out=deepcopy(frames)
    for f,row,ff in zip(out,rows,filtered):
        f['joint_availability_v7_5_1']=row;f['joint_review_v7_5_1']=ff['joint_review_v7_1']
    return out,dict(risk_events=risks,release_events=releases,gate_events=gate_events,
        removed_weak_runs=removed,removed_display_runs=display_removed)
