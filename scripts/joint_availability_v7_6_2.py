"""Bounded foreground hysteresis and tighter-image fast entry, offline only."""
from copy import deepcopy
import math
from scripts.joint_availability_v7_6_1 import ADJUSTMENT
from scripts.joint_availability_v7 import RULES as V7
from scripts.joint_availability_v6 import RULES as V6
from scripts.joint_review_stability_v7_1 import stable_review

RULES=dict(policy='joint-availability-v7.6.2-foreground-boundaries',modes=['entry','hold','both'],
    entry_peak=V7['strong_peak'],hold_peak=(V7['strong_peak']+V6['peak'])/2,
    spread=V7['strong_spread_torso']/2,agreement=V7['strong_agreement_torso']/2,
    reverse_agreement=V7['strong_reverse_agreement_torso']/2,foreground_depth_margin=2*V7['depth_margin_torso'],
    confidence=V6['confidence'],entry_frames=V7['ordinary_confirmation_frames'],entry_seconds=2*V7['fast_confirmation_seconds'],
    hold_max_seconds=V7['ordinary_confirmation_seconds'],max_gap_seconds=V7['max_gap_seconds'],
    scope='Seen-label development, pose depth/crop agreement are uncalibrated risk evidence.',coordinate_updates=False,measurement_approved=False,uses_future_context=True)
ALLOWED_REASONS={'torso_overlap_risk','torso_core_overlap_risk','elbow_occlusion_clearance_unconfirmed','recovery_unconfirmed'}


def support(raw,frame,reverse,j):
    c=raw['checks'];keys=['five_view_min_peak','five_view_spread_torso','five_view_agreement_torso','reverse_agreement_torso']
    if any(not isinstance(c.get(k),(int,float)) or not math.isfinite(c[k]) for k in keys):return False,False
    depths=c.get('depth_behind_front_torso',[])
    if len(depths)!=2 or not all(isinstance(d,(int,float)) and math.isfinite(d) for d in depths):return False,False
    p=frame.get('landmarks');b=reverse.get('landmarks')
    if not p or not b or len(p)!=33 or len(b)!=33:return False,False
    conf=[p[j][3],b[j][3]]
    good=bool(all(math.isfinite(v) for v in conf) and min(conf)>=RULES['confidence'] and
        c.get('foreshortened_forearm_risk') is False and set(raw['reasons'])<=ALLOWED_REASONS and
        c['five_view_spread_torso']<=RULES['spread'] and c['five_view_agreement_torso']<=RULES['agreement'] and
        c['reverse_agreement_torso']<=RULES['reverse_agreement'] and max(depths)<-RULES['foreground_depth_margin'])
    hold=bool(good and c['five_view_min_peak']>=RULES['hold_peak'])
    strict=bool(hold and c['five_view_min_peak']>=RULES['entry_peak'] and ADJUSTMENT in raw['evidence_adjustments'])
    return strict,hold


def refine(frames,proposal,reverse,mode):
    if mode not in RULES['modes']:raise ValueError('Unknown mode')
    if len(frames)!=len(proposal) or len(frames)!=len(reverse):raise ValueError('Aligned frame counts required')
    times=[f['t'] for f in frames]
    if not all(math.isfinite(t) for t in times) or any(b<=a for a,b in zip(times,times[1:])):raise ValueError('Increasing finite timestamps required')
    for a,b,c in zip(frames,proposal,reverse):
        if a['t']!=b['t'] or a['t']!=c['t'] or a['landmarks']!=b['landmarks']:raise ValueError('Aligned times and proposal coordinates required')
    out=deepcopy(frames);events=[];changed=set()
    state={j:dict(strict_start=None,count=0,last_shown_strict=None,previous_shown=False) for j in (13,14)}
    for i,(f,p,b,dest) in enumerate(zip(frames,proposal,reverse,out)):
        dest['joint_review_v7_6_2']=deepcopy(f['joint_review_v7_6_1']);gap=i>0 and times[i]-times[i-1]>RULES['max_gap_seconds']+1e-5
        for j,s in state.items():
            key=str(j);raw=p['joint_availability_v7_6'][key];strict,hold=support(raw,f,b,j)
            if gap:s.update(strict_start=None,count=0,last_shown_strict=None,previous_shown=False)
            if strict:
                if s['strict_start'] is None:s['strict_start']=i
                s['count']+=1
            else:s.update(strict_start=None,count=0)
            shown=f['joint_review_v7_6_1'][key]['review_available'];reason=None
            entry=bool(strict and s['count']>=RULES['entry_frames'] and times[i]-times[s['strict_start']]>=RULES['entry_seconds']-1e-5)
            keep=bool(hold and s['previous_shown'] and s['last_shown_strict'] is not None and times[i]-s['last_shown_strict']<=RULES['hold_max_seconds']+1e-5)
            if not shown:
                if mode in ('entry','both') and entry:reason='tight_foreground_three_frame_recovery'
                elif mode in ('hold','both') and keep:reason='bounded_foreground_current_image_hold'
                if reason:
                    row=deepcopy(raw);previous=list(row['reasons']);row.update(review_available=True,evidence_supported=True,state='supported',reasons=[],
                        review_xy=f['landmarks'][j][:2],segment_id=0,measurement_approved=False,uses_future_context=True,strong_exterior_evidence=False,display_suppressed=False)
                    row['evidence_adjustments'].append(reason);row['checks'].update(boundary_prior_reasons=previous,boundary_strict=strict,boundary_hold_supported=hold,
                        boundary_hold_anchor_t=s['last_shown_strict'],boundary_entry_count=s['count'])
                    dest['joint_review_v7_6_2'][key]=row;shown=True;changed.add(key);events.append(dict(index=i,joint=j,reason=reason))
            if shown and strict:s['last_shown_strict']=times[i]
            elif not shown or not hold:s['last_shown_strict']=None
            # A lower-score held point must never renew the strict-evidence time anchor.
            s['previous_shown']=shown
    for key in changed:
        segment=-1;active=False
        for i,f in enumerate(out):
            r=f['joint_review_v7_6_2'][key];shown=r['review_available'];gap=i>0 and times[i]-times[i-1]>RULES['max_gap_seconds']+1e-5
            if shown and (not active or gap):segment+=1
            r['segment_id']=segment if shown else None;active=shown
    adapter=deepcopy(out)
    for f in adapter:f['joint_availability_v7']=deepcopy(f['joint_review_v7_6_2'])
    filtered,removed=stable_review(adapter)
    for original,f,ff in zip(frames,out,filtered):
        for key in changed:
            f['joint_review_v7_6_2'][key]=deepcopy(ff['joint_review_v7_1'][key])
            if original['joint_review_v7_6_1'][key]['review_available'] and not f['joint_review_v7_6_2'][key]['review_available']:raise AssertionError('Existing display must be preserved')
    return out,dict(events=events,short_runs_removed=removed)
