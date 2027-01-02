"""Recheck resolution effects. Run from package root with python -B code/checks/grid_refinement.py."""
from pathlib import Path
import json, math, sys
import numpy as np
out = Path(__file__).resolve().parents[1] / "data"
sys.path.insert(0, str(out.parent / "simulations"))
import volume_clock as vc
import distance_screen as ps

def split(z, rho, e):
    fine = np.empty((len(z), 1+2*e.shape[1]))
    fine[:,0] = z[:,0]
    q = math.hypot(1.,rho)
    fine[:,1::2] = (rho*z[:,1:]+e)/q
    fine[:,2::2] = (z[:,1:]-rho*e)/q
    return fine

def check_overlap(original, replay):
    """Compare path identities on the shared grid before computing paired losses."""
    if original.shape != replay.shape or original.shape[-1] != 6:
        raise ValueError("Incompatible path arrays")
    for col, name in ((0, "outcome"), (1, "reported time")):
        if not np.array_equal(original[..., col], replay[..., col]):
            raise AssertionError("Reference path mismatch: " + name)
    for floor in (.1, .01, .001):
        if not np.array_equal(original[..., 2] > floor, replay[..., 2] > floor):
            raise AssertionError("Reference path mismatch: floor")


def nested(tau):
    # The two pre-existing levels use the published 128-path batch sequence.
    rng = np.random.default_rng(46042)
    refine = np.random.default_rng(46043)
    extra = np.random.default_rng(46301)
    blocks = []
    for _ in range(32):
        z = rng.standard_normal((128,96*256+1))
        for k in (9,10):
            z = split(z, math.exp(-2.**(-k)/tau),refine.standard_normal(z[:,1:].shape))
        # Replay the shared grid directly, before two additional splits.
        reference = vc.sample(z,1/1024,tau,np.array([1]),np.array([.06,.1]),vc.initial())
        for j, zz in enumerate(np.split(z,8)):
            for k in (11,12):
                zz = split(zz, math.exp(-2.**(-k)/tau),extra.standard_normal(zz[:,1:].shape))
            refined = vc.sample(zz,1/4096,tau,np.array([4,2,1]),np.array([.06,.1]),vc.initial())
            check_overlap(reference[:,0,16*j:16*(j+1)], refined[:,0])
            blocks.append(refined)
    all_z = np.concatenate(blocks,axis=2)
    saved = json.loads((out/"volume_clock.json").read_text())
    for alpha, z in zip([.06,.1],all_z):
        old = next(d['rows'][-1] for d in saved['runs'] if (d['tau'],d['alpha'])==(tau,alpha))
        rows = vc.stats(z)
        assert old['counts']==rows[0]['counts']
        assert old['reach_above_floor']==rows[0]['reach_above_floor']
        for row in rows:
            assert sum(row['counts'])==4096 and row['counts'][4]==0
        changed = [dict(loss=int(np.sum((x[:,0]==2)&(y[:,0]!=2))),
                        gain=int(np.sum((x[:,0]!=2)&(y[:,0]==2))))
                   for x,y in zip(z,z[1:])]
        print('nested',tau,alpha,[rr['counts'][2] for rr in rows],changed,flush=True)
        yield dict(tau=tau,alpha=alpha,steps=[1024,2048,4096],rows=rows,changes=changed)

def scale_grid():
    # Pair the two discretizations at fixed resolution only. Use separate
    # streams across resolutions. No path matching with the volume solver.
    for k in [400,800,1600,3200]:
        for tau,alpha in [(4.,.1),(1.,.06)]:
            seed = 46310+10*k+int(tau)
            results = []
            for predictable in (True,False):
                rng = np.random.default_rng(seed)
                arr = []
                for _ in range(8):
                    om,ob=np.full(512,.143),np.full(512,.02237)
                    u = np.linspace(-math.log(10001.),0.,k)
                    H,ok,*_ = ps.simulate_coupled_batch(u,om,ob,alpha,tau,"M2_OU",rng,predictable=predictable)
                    score=np.full(512,np.inf)
                    if ok.any():
                        score[ok] = ps.compute_screen_observables(u,H[ok],om[ok],ob[ok])['chi2_total']
                    assert np.isfinite(score[ok]).all()
                    arr.append(score)
                results.append(np.concatenate(arr))
            p,q=results
            both=np.isfinite(p)&np.isfinite(q)
            row=dict(tau=tau,alpha=alpha,nodes=k,seed=seed,
                      completed=[int(np.isfinite(x).sum()) for x in results],
                      both_completed=int(both.sum()),
                      median_abs_score_difference=float(np.median(np.abs(p[both]-q[both]))))
            print(row,flush=True)
            yield row

if __name__=="__main__":
    if not __debug__: raise RuntimeError('Use Python with assertions enabled.')
    scale=list(scale_grid())
    vol=[row for t in (4.,1.) for row in nested(t)]
    (out/'grid_refinement.json').write_bytes((json.dumps(dict(n=4096,scale=scale,volume=vol),
            indent=2,allow_nan=False)+'\n').encode())
