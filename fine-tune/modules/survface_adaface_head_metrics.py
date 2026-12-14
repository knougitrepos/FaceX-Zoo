"""Raw development operating points and paired ID-cluster resampling. No model selection."""
import math

import numpy as np

from . import survface_adaface_head_lr as h
from . import survface_clean_v3_controls as d
from . import survface_clean_v3_promotion as g

POLICIES = ("matched_fp", "global_safe")
POINTS = tuple((arm,e) for e in h.EPOCHS for arm in ("B3","N1"))
DRAWS = d.GATE["bootstrap_draws"]


def shared_budgets(negatives, targets):
    """Largest count achievable by all score sets without splitting any ties."""
    shared = None
    n = len(negatives[0])
    for scores in negatives:
        if not n or len(scores)!=n or not np.isfinite(scores).all():
            raise ValueError("Invalid matched cohort")
        sizes = np.unique(scores,return_counts=True)[1]
        possible = {0,*np.cumsum(sizes[::-1]).tolist()}
        shared = possible if shared is None else shared & possible
    return {p:max(k for k in shared if k<=math.floor(n*p)) for p in targets}


def extract_scores(vectors, dev):
    roles, identities = (np.asarray([r[k] for r in dev]) for k in (0,1))
    q = roles[roles!="gallery"]
    best,genuine,ranks = d.template_scores(vectors,roles,identities)
    unknown = np.isin(q,d.DEV_UNKNOWN_ROLES)
    fit,safe,audit = (q==r for r in d.DEV_UNKNOWN_ROLES[1:])
    if (len(genuine)!=1536 or int((roles=="gallery").sum())!=512 or int(unknown.sum())!=4096
            or any(int(mask.sum())!=1024 for mask in (fit,safe,audit))
            or not np.isfinite(best).all() or not np.isfinite(genuine).all()):
        raise ValueError("Invalid development scores")
    scores = dict(fit=best[fit].astype(np.float64), safety=best[safe].astype(np.float64),
                  negative=best[audit].astype(np.float64), genuine=genuine, ranks=ranks)
    summary = dict(rank1=int((ranks==1).sum()), top20=int((ranks<=20).sum()),
                   genuine_median=float(np.median(genuine)))
    for prefix,mask in (("all",unknown),("audit",audit)):
        maxima = best[mask].astype(np.float64)
        vec = vectors[roles!="gallery"][mask]
        high = maxima>=d.cosine_bound(maxima,.10)
        summary.update({prefix+"_"+k:v for k,v in dict(
            n=len(maxima), ge_095=int((maxima>=.95).sum()), high_n=int(high.sum()),
            length=float(np.linalg.norm(vec.mean(axis=0,dtype=np.float64))),
            high_length=float(np.linalg.norm(vec[high].mean(axis=0,dtype=np.float64))),
            q50=float(np.quantile(maxima,.5)), q90=float(np.quantile(maxima,.9)),
            q95=float(np.quantile(maxima,.95)), q99=float(np.quantile(maxima,.99)),
            maximum=float(maxima.max())).items()})
    return scores,summary


def id_bootstrap(dev):
    registered,unknown = (np.asarray([x[1] for x in dev if x[0]==role]) for role in ("probe","dev_unknown_eval"))
    if (np.unique(registered).size!=256 or np.unique(unknown).size!=128
            or set(np.unique(registered,return_counts=True)[1])!={6}
            or set(np.unique(unknown,return_counts=True)[1])!={8}):
        raise ValueError("Unexpected development identity cluster sizes")
    boot = g.bootstrap_weights(registered)
    _,labels = np.unique(unknown,return_inverse=True)
    u = np.random.default_rng(d.SEED+1).multinomial(128,np.full(128,1/128),size=DRAWS)
    return boot,(u,labels,u @ np.bincount(labels))


def interval(values):
    return tuple(map(float,np.quantile(values,[.025,.975])))


def resampled(flags,boot):
    weights,labels,total = boot
    per_id = np.bincount(labels,weights=flags.astype(int),minlength=weights.shape[1]).astype(np.int64)
    return (weights @ per_id)/total


def measured(scores, policy, target, shared, reg_boot, unknown_boot):
    fit,safety,negative,genuine,ranks = (scores[k] for k in ("fit","safety","negative","genuine","ranks"))
    if policy=="global_safe":
        tau = d.safe_boundary(fit,safety,target)
    elif policy=="matched_fp":
        tau = d.cosine_bound(negative,shared/len(negative))
    else:
        raise ValueError(policy)
    hits = (ranks<=20)&(genuine>=tau)
    errors = negative>=tau
    tp,fp = int(hits.sum()),int(errors.sum())
    missed = int((ranks>20).sum())
    rejected = int(((ranks<=20)&(genuine<tau)).sum())
    if missed+rejected+tp!=len(genuine) or (policy=="matched_fp" and fp!=shared):
        raise ValueError("Incorrect rank, threshold or FP accounting")
    lo,hi = interval(resampled(hits,reg_boot))
    flo,fhi = interval(resampled(errors,unknown_boot)) if policy=="global_safe" else (None,None)
    result = dict(policy=policy,target=target,budget=math.floor(target*len(negative)),threshold=tau,
                  registered=len(genuine),non_mated=len(negative),tp=tp,fp=fp,tpir=tp/len(genuine),
                  realized_fpir=fp/len(negative),target_met=fp/len(negative)<=target,
                  tpir_ci_low=lo,tpir_ci_high=hi,fpir_ci_low=flo,fpir_ci_high=fhi,
                  fit_fpir=float((fit>=tau).mean()) if policy=="global_safe" else None,
                  safety_fpir=float((safety>=tau).mean()) if policy=="global_safe" else None,
                  rank1=int((ranks==1).sum()),top20=int((ranks<=20).sum()),
                  rank_fail=missed,threshold_fail=rejected)
    return result,hits,errors


def contrasts():
    by_rate = [(("B3",e),("N1",e)) for e in h.EPOCHS]
    by_time = [((a,e0),(a,e1)) for a in ("B3","N1") for e0,e1 in ((10,20),(10,40),(20,40))]
    return by_rate+by_time


def tables(all_scores, dev):
    if set(all_scores)!=set(POINTS):
        raise ValueError("All six checkpoints are required")
    budgets = shared_budgets([all_scores[k]["negative"] for k in POINTS],h.TARGETS)
    reg,unknown = id_bootstrap(dev)
    metrics,paired = [],[]
    for policy in POLICIES:
        for p in h.TARGETS:
            results = {}
            for key in POINTS:
                arm,epoch = key
                row,hits,errors = measured(all_scores[key],policy,p,budgets[p],reg,unknown)
                metrics.append(dict(arm=arm,epoch=epoch,**row))
                results[key] = row,hits,errors
            for ref,candidate in contrasts():
                r0,h0,f0 = results[ref]
                r1,h1,f1 = results[candidate]
                comparison = g.compare(h0,h1,reg)
                if comparison["gained"]-comparison["lost"]!=r1["tp"]-r0["tp"]:
                    raise ValueError("Paired improvement mismatch")
                fp = g.compare(f0,f1,unknown) if policy=="global_safe" else {}
                paired.append(dict(reference=ref[0],reference_epoch=ref[1],candidate=candidate[0],
                                   candidate_epoch=candidate[1],policy=policy,target=p,
                                   ref_tp=r0["tp"],candidate_tp=r1["tp"],ref_fp=r0["fp"],candidate_fp=r1["fp"],
                                   **comparison,fp_delta_pp=100*(r1["realized_fpir"]-r0["realized_fpir"]),
                                   fp_ci_low_pp=fp.get("ci_low_pp"),fp_ci_high_pp=fp.get("ci_high_pp")))
    return metrics,paired


def attainable_cuts(scores, sample_weights, limit):
    """Per draw, map every feasible FP count up to limit to the next excluded score + 1 ulp."""
    levels,index = np.unique(scores,return_inverse=True)
    order = np.argsort(-index,kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(index[order]))+1]
    grouped = np.add.reduceat(sample_weights[:,order],starts,axis=1)
    before = np.cumsum(grouped,axis=1)-grouped
    rows,columns = np.nonzero((grouped>0)&(before<=limit))
    grid = np.full((len(sample_weights),limit+1),np.nan)
    grid[rows,before[rows,columns]] = np.nextafter(levels[::-1][columns].astype(np.float64),np.inf)
    return grid


def joint_sensitivity(all_scores, dev):
    """Secondary check: resample both sets of identities and recompute common FP counts and cuts."""
    reg,unknown = id_bootstrap(dev)
    result = np.empty((DRAWS,len(POINTS),len(h.TARGETS)),dtype=np.float64)
    budgets = np.empty((DRAWS,len(h.TARGETS)),dtype=int)
    limits = [int(1024*p) for p in h.TARGETS]
    for begin in range(0,DRAWS,128):
        batch = slice(begin,min(begin+128,DRAWS))
        wu = unknown[0][batch][:,unknown[1]]
        wr = reg[0][batch][:,reg[1]]
        grids = [attainable_cuts(all_scores[k]["negative"],wu,max(limits)) for k in POINTS]
        available = np.logical_and.reduce([np.isfinite(a) for a in grids])
        for j,limit in enumerate(limits):
            chosen = limit-np.argmax(available[:,limit::-1],axis=1)
            budgets[batch,j] = chosen
            for i,k in enumerate(POINTS):
                tau = grids[i][np.arange(len(chosen)),chosen,None]
                s = all_scores[k]
                count = np.sum((s["negative"]>=tau)*wu,axis=1)
                if not np.array_equal(count,chosen):
                    raise ValueError("Resampled FP counts are unmatched")
                hits = (s["ranks"]<=20)&(s["genuine"]>=tau)
                result[batch,i,j] = np.sum(hits*wr,axis=1)/reg[2][batch]
    rows = []
    for ref,candidate in contrasts():
        for j,p in enumerate(h.TARGETS):
            a,b = result[:,POINTS.index(ref),j],result[:,POINTS.index(candidate),j]
            lo,hi = interval(100*(b-a))
            rows.append(dict(reference=ref[0],reference_epoch=ref[1],candidate=candidate[0],
                             candidate_epoch=candidate[1],target=p,draws=DRAWS,nominal_budget=limits[j],
                             min_common_fp=int(budgets[:,j].min()),median_common_fp=float(np.median(budgets[:,j])),
                             full_budget_fraction=float((budgets[:,j]==limits[j]).mean()),
                             joint_low_pp=lo,joint_high_pp=hi))
    return rows

