import numpy as np
import pytest
import torch
from torch import nn

from modules import survface_recipe_timing as t
from modules import survface_recipe_evaluation as ev


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.conv = nn.Conv2d(3,4,1,bias=False)
        self.backbone.norm = nn.BatchNorm2d(4)
        self.backbone.bn = nn.BatchNorm1d(4)
        self.backbone.bn.bias.requires_grad_(False).zero_()
        self.head = nn.Linear(4,3)

    def forward(self,x):
        b = self.backbone
        return self.head(b.bn(b.norm(b.conv(x)).relu().mean(dim=(2,3))))


@pytest.mark.parametrize("arm,epoch,lr,bn",[
    (t.C,1,.001,True),(t.C,4,.001,True),(t.C,10,.001,True),
    (t.C,11,.0001,True),(t.C,21,.00001,True),(t.C,31,.000001,True),
    (t.EARLY,4,.0001,False),(t.LATE,10,.0001,False),
])
def test_epoch_updates(arm,epoch,lr,bn):
    torch.manual_seed(8972)
    m = Toy()
    opt = t.d.clean.optimizer_for(m,"finetune",t.recipe(arm))
    layers = t.configure(m,opt,arm,epoch)
    assert [group["lr"] for group in opt.param_groups]==pytest.approx([lr if arm==t.C else .0002,lr,lr])
    assert layers[0].training==bn and layers[0].weight.requires_grad==bn
    before = {k:v.detach().clone() for k,v in m.state_dict().items()}
    m(torch.randn(8,3,5,5)).square().mean().backward()
    opt.step()
    updated = {k for k,v in m.state_dict().items() if not torch.equal(v,before[k])}
    for name in ("weight","bias","running_mean","running_var","num_batches_tracked"):
        assert ("backbone.norm."+name in updated)==bn
    assert "backbone.conv.weight" in updated and "backbone.bn.weight" in updated and "head.weight" in updated
    assert "backbone.bn.bias" not in updated
    assert t.counters(layers+[m.backbone.bn])==[int(bn),1]


def test_prefix_treatment():
    assert t.BRANCH=={t.EARLY:t.DEG,t.LATE:t.BASE}
    assert t.C not in t.BRANCH
    assert t.SCHEDULE[t.C]["degradation_epochs"]==[]
    assert t.SCHEDULE[t.EARLY]["degradation_epochs"]==[1,2,3]
    assert t.SCHEDULE[t.LATE]["degradation_epochs"]==list(range(4,11))
    assert t.recipe(t.C)["warmup_epochs"]==0
    assert t.recipe(t.C)["backbone_lr"]==.001


def test_roc_rejects_ties_and_requires_genuine_score_and_rank():
    scores = np.array([.9,.9,.6,.5,.4],np.float32)
    row,hits = ev.diagnostic(scores,np.array([.95,.99,.1]),np.array([20,21,1]),.20)
    assert row["fp"]==0 and row["tp"]==1 and row["threshold_fail"]==1
    assert hits.tolist()==[True,False,False]


def test_paired_interaction_and_shape():
    inputs = {(arm,epoch,policy,variant):np.full(12,arm==t.DEG,dtype=bool)
              for arm,epochs in ev.EPOCHS.items() for epoch in epochs
              for policy in ("global_safe","dev_roc") for variant in t.d.VARIANTS}
    result = ev.paired(inputs,np.repeat([0,1],6))
    assert len(result)==112
    subset = [row for row in result if row["candidate"]=="both_minus_early"]
    assert len(subset)==12 and all(row["ci_low_pp"]==row["ci_high_pp"]==100 for row in subset)


def test_training_source_integrity():
    _,train,dev,desc = t.cohort()
    assert len(train)==166432 and len(dev)==6144
    assert desc["identities"]["train"]==3487
    for arm,ref in t.BRANCH.items():
        params = t.settings(arm,train,{},False)
        state = t.d.read_json(t.ROOT/"inputs"/ref/"progress.json")
        assert params["warmup"]["checkpoint"]==state["checkpoints"]["3"]
        assert params["warmup"]["source_plan_sha256"]==state["plan_sha256"]
