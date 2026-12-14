"""End-to-end CPU checks of the development-only reporting contract."""
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from modules import survface_adaface_head_eval as e


def toy_dev():
    gallery = [("gallery",i) for i in range(256) for _ in range(2)]
    probes = [("probe",i) for i in range(256) for _ in range(6)]
    unknown = [(r,256+128*k+i) for k,r in enumerate(e.d.DEV_UNKNOWN_ROLES)
               for i in range(128) for _ in range(8)]
    return gallery+probes+unknown


def test_bundle_and_raw_replay_with_both_retention_modes(tmp_path,monkeypatch):
    monkeypatch.setattr(e.m,"DRAWS",32)
    monkeypatch.setitem(e.d.GATE,"bootstrap_draws",32)
    dev = toy_dev()
    vectors = np.random.default_rng(1234).normal(size=(len(dev),32)).astype(np.float32)
    vectors /= np.linalg.norm(vectors,axis=1,keepdims=True)
    scores,desc = e.m.extract_scores(vectors,dev)
    original, _ = e.ev.evaluate(vectors,dev)
    assert desc["all_n"]==4096 and desc["audit_n"]==1024
    observations = {k:[x for x in original if x["variant"]=="raw"] for k in e.m.POINTS}
    copies = {k:scores for k in e.m.POINTS}
    metrics,paired = e.m.tables(copies,dev)
    e.cross_check(metrics,observations)
    assert all(x["delta_pp"]==0 for x in paired)
    data = {"metrics.csv":metrics, "paired.csv":paired,"sensitivity.csv":e.m.joint_sensitivity(copies,dev),
            "concentration.csv":[dict(arm=a,epoch=n,**desc) for a,n in e.m.POINTS],
            "training.csv":[dict(arm=a,epoch=n,finite=True) for a in e.h.ARMS for n in range(1,41)],
            "checkpoint_health.csv":[dict(arm=a,epoch=n,cuda_rng_matches_other_arm=True) for a,n in e.m.POINTS]}
    inputs = tmp_path/"inputs"
    inputs.mkdir()
    e.d.write_json(inputs/"development_byte_audit.json",dict(status="synthetic"))
    monkeypatch.setattr(e,"ROOT",tmp_path)
    contract = dict(example=True)
    uid = "ada-head-"+e.d.digest(contract)[:20]
    folder = tmp_path/uid
    folder.mkdir()
    e.write_bundle(folder,uid,contract,dict(keep_raw_results=False),data,[])
    assert e.verify(folder)["raw_vectors"]==[]
    archive = e.make_archive(folder)
    assert e.make_archive(folder)==archive
    assert not (tmp_path/"raw").exists()
    raw = e.raw_output(tmp_path,uid,"B3",10,vectors)
    assert np.array_equal(np.load(raw["file"],allow_pickle=False),vectors)
    assert (e.raw_output(tmp_path,uid,"B3",10,vectors))==raw
    with pytest.raises(ValueError):
        e.raw_output(tmp_path,uid,"B3",10,-vectors)
    with ZipFile(archive["archive"]) as z:
        assert not any(name.endswith((".npy",".pt")) for name in z.namelist())
    with (folder/"metrics.csv").open("a",encoding="utf-8") as f:
        f.write("tamper\n")
    with pytest.raises(ValueError):
        e.verify(folder)


def test_reject_partial_and_stale_outputs(tmp_path):
    with pytest.raises(ValueError,match="Both completed"):
        e.publish(tmp_path,tmp_path/"results")
    with pytest.raises(ValueError):
        e.cross_check([],{})


def test_state_digest_includes_tensor_name_and_counter():
    x = {"a":torch.tensor([2.,3.]),"b":torch.tensor([2.,3.]),"c":torch.tensor(2)}
    assert e.digest_tensors(x,["a"])!=e.digest_tensors(x,["b"])
    sha = e.digest_tensors(x,["c","a"])
    assert sha==e.digest_tensors(x,["a","c"])
    x["c"]+=1
    assert sha!=e.digest_tensors(x,["a","c"])


def test_changing_bn_or_frozen_features_rejected():
    rows = [dict(arm=a,epoch=n,bn2d_sha256=a,features_sha256=str(n),cuda_rng_sha256=str(n),torch_rng_sha256=str(n))
            for a,n in e.m.POINTS]
    e.check_health(rows)
    assert all(row["cuda_rng_matches_other_arm"] for row in rows)
    bad_bn = [dict(x) for x in rows]
    bad_bn[0]["bn2d_sha256"]="corrupt"
    with pytest.raises(ValueError):
        e.check_health(bad_bn)
    rows[0]["features_sha256"]=rows[2]["features_sha256"]
    with pytest.raises(ValueError):
        e.check_health(rows)

