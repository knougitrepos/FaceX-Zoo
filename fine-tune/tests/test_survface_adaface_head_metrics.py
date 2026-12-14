"""The operating points count genuine matches, do not split ties, and respect identity clusters."""
import numpy as np
import pytest

from modules import survface_adaface_head_metrics as m


def unit_boot(n):
    return np.ones((2,n),int), np.arange(n), np.full(2,n)


def test_shared_count_reduces_for_ties_in_either_arm():
    a = np.array([.99,.95,.95,.90,.80,.75,.60,.50,.45,.42])
    b = np.array([.99,.96,.95,.90,.80,.75,.60,.50,.45,.42])
    assert m.shared_budgets([a,b],[.2,.3,.01])=={.2:1,.3:3,.01:0}
    with pytest.raises(ValueError):
        m.shared_budgets([a,b[:-1]],[.1])


def test_threshold_counts_only_genuine_hits_and_keeps_fixed_boundary():
    scores = dict(fit=np.array([.95,.91,.63,.62]),safety=np.array([.85,.81,.55,.54]),
                  negative=np.array([.95,.83,.81,.5]),
                  genuine=np.array([.85,.94,.83,.99]),ranks=np.array([20,21,1,1]))
    matched,hits,fp = m.measured(scores,"matched_fp",.25,1,unit_boot(4),unit_boot(4))
    assert hits.tolist()==[True,False,False,True]
    assert fp.tolist()==[True,False,False,False]
    assert (matched["rank_fail"],matched["threshold_fail"],matched["tp"])==(1,1,2)
    assert matched["threshold"]==np.nextafter(.83,np.inf)
    fixed,hits,_ = m.measured(scores,"global_safe",.25,1,unit_boot(4),unit_boot(4))
    assert fixed["threshold"]==np.nextafter(.91,np.inf) and fixed["tp"]==1
    assert hits.tolist()==[False,False,False,True]
    scores["negative"] = np.array([.99,.98,.95,.81])
    other,_,_ = m.measured(scores,"global_safe",.25,1,unit_boot(4),unit_boot(4))
    assert other["threshold"]==fixed["threshold"] and not other["target_met"]


def test_resampled_achievable_boundaries_match_independent_expansion():
    scores = np.array([.5,.2,.8,.9,.7,.5,.85,.6,.66,.65])
    weights = np.random.default_rng(8972).multinomial(len(scores),np.full(len(scores),.1),100)
    grid = m.attainable_cuts(scores,weights,4)
    for counts,cuts in zip(weights,grid,strict=True):
        expanded = np.repeat(scores,counts)
        sequence = np.sort(expanded)[::-1]
        for j,tau in enumerate(cuts):
            if j>0 and sequence[j-1]==sequence[j]:
                assert np.isnan(tau)
            else:
                assert tau==np.nextafter(sequence[j],np.inf)
                assert (expanded>=tau).sum()==j


def test_complete_matrix_with_duplicate_scores(monkeypatch):
    monkeypatch.setattr(m,"DRAWS",32)
    monkeypatch.setitem(m.d.GATE,"bootstrap_draws",32)
    roles = [("probe",i) for i in range(256) for _ in range(6)]
    roles += [("dev_unknown_eval",i+256) for i in range(128) for _ in range(8)]
    rng = np.random.default_rng(8972)
    neg = rng.integers(0,75,size=1024).astype(float)/100
    scores = {key:dict(fit=neg,safety=neg,negative=neg,genuine=np.linspace(.1,.85,1536),
                       ranks=rng.integers(1,25,size=1536)) for key in m.POINTS}
    scores["N1",10] = scores["B3",10]
    rows,paired = m.tables(scores,roles)
    assert (len(rows),len(paired))==(36,54)
    for p in m.h.TARGETS:
        subset = [r for r in rows if r["policy"]=="matched_fp" and r["target"]==p]
        assert len({r["fp"] for r in subset})==1 and all(r["fp"]<=int(p*1024) for r in subset)
    joint=m.joint_sensitivity(scores,roles)
    assert len(joint)==27
    assert all(row["joint_low_pp"]==row["joint_high_pp"]==0. for row in joint[:3])
    assert all(row["delta_pp"]==row["ci_low_pp"]==row["ci_high_pp"]==0.
               for row in paired if row["candidate"]=="N1" and row["candidate_epoch"]==10)
    del scores["N1",40]
    with pytest.raises(ValueError):
        m.tables(scores,roles)

