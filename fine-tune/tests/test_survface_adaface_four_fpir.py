"""Test development replay, calibration separation and preservation of tied negatives."""
import numpy as np
import pytest

from modules import survface_adaface_four_fpir as four


def toy():
    rows = [("gallery",i) for i in range(256) for _ in range(2)]
    rows.extend(("probe",i) for i in range(256) for _ in range(6))
    rows.extend((role,256+128*k+i) for k,role in enumerate(four.d.DEV_UNKNOWN_ROLES)
                for i in range(128) for _ in range(8))
    v = np.random.default_rng(8972).normal(size=(len(rows),32)).astype(np.float32)
    v /= np.linalg.norm(v,axis=1,keepdims=True)
    return v,rows


def test_freeze_excludes_audit_probes_and_direction_fit():
    v,rows = toy()
    s,cuts,_ = four.score_one(v,rows)
    assert set(cuts)=={.2,.1,.05,.01}
    for t,c in cuts.items():
        assert c["threshold"]==four.d.safe_boundary(s["fit"],s["safety"],t)
        assert c["fit_fp"]<=int(1024*t) and c["safety_fp"]<=int(1024*t)
    for i,(role,_) in enumerate(rows):
        if role in ("probe","dev_direction_fit","dev_unknown_eval"):
            v[i]=v[0]
    assert four.freeze(v,rows)[0]==cuts


def test_all_four_targets_equal_fp_ties_and_true_fixed_fpir(monkeypatch):
    monkeypatch.setattr(four.m,"DRAWS",30)
    monkeypatch.setitem(four.d.GATE,"bootstrap_draws",30)
    v,rows=toy()
    score,cut,_=four.score_one(v,rows)
    all_scores={k:dict(score,negative=np.arange(1024,dtype=float)/1024) for k in four.m.POINTS}
    all_scores["N1",20]["negative"][819]=all_scores["N1",20]["negative"][820]
    all_cuts={k:cut for k in four.m.POINTS}
    metrics,paired,thresholds=four.matrix(all_scores,all_cuts,rows)
    assert (len(metrics),len(paired),len(thresholds))==(48,72,24)
    assert {r["fp"] for r in metrics if r["policy"]==four.A and r["target"]==.2}=={203}
    assert {r["budget"] for r in metrics if r["policy"]==four.A}=={204,102,51,10}
    for row in metrics:
        if row["policy"]==four.B:
            assert row["threshold"]==cut[row["target"]]["threshold"]
            assert not row["target_met"]
    sensitivity=four.sensitivity(all_scores,rows)
    assert len(sensitivity)==36
    legacy=four.m.joint_sensitivity(all_scores,rows)
    assert [r for r in sensitivity if r["target"]!=.2]==legacy
    del all_scores["B3",10]
    with pytest.raises(ValueError):
        four.matrix(all_scores,all_cuts,rows)


def test_four_policy_compatible_with_old_calculations(monkeypatch):
    monkeypatch.setattr(four.m,"DRAWS",30)
    monkeypatch.setitem(four.d.GATE,"bootstrap_draws",30)
    vectors,rows=toy()
    score,cut,stats=four.score_one(vectors,rows)
    scores={k:score for k in four.m.POINTS}
    cuts={k:cut for k in four.m.POINTS}
    metrics,paired,_=four.matrix(scores,cuts,rows)
    old_metrics,old_paired=four.m.tables(scores,rows)
    assert [r for r in metrics if r["target"]!=.2]==old_metrics
    assert [r for r in paired if r["target"]!=.2]==old_paired
    orig,_=four.ev.evaluate(vectors,rows)
    for r in metrics:
        prior=next(x for x in orig if x["variant"]=="raw" and x["target"]==r["target"]
                   and x["policy"]==("dev_roc" if r["policy"]==four.A else "global_safe"))
        for k in ("tp","fp","threshold","top20","threshold_fail","rank_fail"):
            assert prior[k]==r[k]
    assert stats["audit_n"]==1024

