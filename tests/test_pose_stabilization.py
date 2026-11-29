from copy import deepcopy
import pytest
from backend.pose_stabilization import stabilize_slow_arm


def frames(hand='right'):
    rows=[]
    for i in range(5):
        p=[[.5,.5,0,1] for _ in range(33)]
        for j,xy in {11:(.45,.3),12:(.55,.3),23:(.45,.5),24:(.55,.5),
                     13:(.4,.35),14:(.6,.35),15:(.4,.25),16:(.6,.25)}.items():p[j][:2]=xy
        rows.append({'t':i/30,'landmarks':p,'angle':90.,'quality':{'excluded':False}})
    return rows


@pytest.mark.parametrize('hand,wrist',[('right',16),('left',15)])
def test_stationary_jitter_is_reduced_without_mutating_source_or_confidence(hand,wrist):
    source=frames();source[2]['landmarks'][wrist][0]+=.006
    saved=deepcopy(source)
    result=stabilize_slow_arm(source,1000,1000,hand)
    assert result[2]['landmarks'][wrist][:2]==source[1]['landmarks'][wrist][:2]
    assert result[2]['stabilization']['applied']
    assert source==saved
    assert all(a['landmarks'][wrist][2:]==b['landmarks'][wrist][2:] for a,b in zip(source,result))
    assert result[0]['landmarks']==source[0]['landmarks'] and result[-1]['landmarks']==source[-1]['landmarks']


@pytest.mark.parametrize('missing',['angle','confidence','shape','outside','no_pose'])
def test_missing_observations_are_not_filled_or_bridged(missing):
    source=frames();source[2]['landmarks'][16][0]+=.006
    if missing=='angle':source[2]['angle']=None
    if missing=='confidence':source[2]['landmarks'][14][3]=.55
    if missing=='shape':source[2]['quality']['excluded']=True
    if missing=='outside':source[2]['landmarks'][14][0]=1.1
    if missing=='no_pose':source[2]['landmarks']=None
    result=stabilize_slow_arm(source,1000,1000)
    assert all(not r['stabilization']['applied'] for r in result)
    assert all(a['landmarks']==b['landmarks'] for a,b in zip(source,result))


def test_fast_motion_and_time_gaps_remain_unchanged():
    source=frames()
    for i,f in enumerate(source):f['landmarks'][16][0]+=.03*i
    result=stabilize_slow_arm(source,1000,1000)
    assert all(a['landmarks']==b['landmarks'] for a,b in zip(source,result))
    source=frames();source[2]['t']=.5
    result=stabilize_slow_arm(source,1000,1000)
    assert all(not r['stabilization']['applied'] for r in result)
