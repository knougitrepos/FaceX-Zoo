"""Regression checks for the two-arm, development-only head LR study."""
import pytest

from modules import survface_adaface_head_lr as study


def test_only_head_rate_varies():
    b3, n1 = study.recipe("B3"),study.recipe("N1")
    assert {k for k in b3 if b3[k]!=n1[k]} == {"head_lr"}
    assert b3["head_lr"]==.0002 and n1["head_lr"]==.001
    assert study.d.ARMS[study.DEG]==("resize_only", .0001, True)
    assert study.EPOCHS==(10,20,40) and study.TARGETS==(.1,.05,.01)
    assert b3["epochs"]==40 and b3["classes"]==3487 and b3["images"]==166432
    assert b3["warmup_epochs"]==3 and b3["batch"]==64
    assert study.d.EpochBatchSampler(166432,64,study.d.SEED).total_batches==study.STEPS
    with pytest.raises(ValueError):
        study.recipe("other")


@pytest.mark.parametrize("epoch,scale",[(1,1.),(3,1.),(4,1.),(10,1.),(11,.1),(20,.1),
                                        (21,.01),(30,.01),(31,.001),(40,.001)])
def test_reference_rates(epoch,scale):
    for arm,head in (("B3",.0002),("N1",.001)):
        assert study.rates(arm,epoch)==pytest.approx([head*scale,.0001*scale,.0001*scale],abs=1e-15)


def test_wrong_receipt_cannot_trigger_loading(tmp_path):
    with pytest.raises(ValueError,match="filename"):
        study.verify_payload(tmp_path,dict(file="epoch_09.pt"),"k","B3",10)
    (tmp_path/"epoch_10.pt").write_bytes(b"stale")
    with pytest.raises(ValueError,match="Digest"):
        study.verify_payload(tmp_path,dict(file="epoch_10.pt",sha256="bad"),"k","B3",10)


def test_no_prefix_injection_or_deferred_n1(tmp_path):
    for arm,e in (("B3",10),("N1",11)):
        state=dict(plan_sha256="ok",epochs=[dict(epoch=e)],latest={},checkpoints={str(e):{}})
        with pytest.raises(ValueError,match="progress"):
            study.check_state(tmp_path,state,arm,"ok",False)

