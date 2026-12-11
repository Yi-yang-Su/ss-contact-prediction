"""Fixed C2 paired-seed intervals and clustered fixed-checkpoint bootstrap."""
from math import fsum, sqrt
import numpy as np

DRAWS = 5000
DRAW_SEED = 20261120
T_975_DF2 = 4.302652729696142
SS5_TO_SS3 = np.array([0, 1, 0, 2, 2])


def seed_interval(seed_effects):
    effects = np.asarray(seed_effects, dtype=np.float64)
    assert effects.shape == (3,) and np.isfinite(effects).all()
    center = fsum(float(x) for x in effects)/3
    sd = sqrt(fsum((float(x)-center)**2 for x in effects)/2)
    error = T_975_DF2 * sd / sqrt(3)
    return dict(mean=center, sample_sd=sd, t_ci95_low=center-error, t_ci95_high=center+error, n_seeds=3, degrees_of_freedom=2)


def divide(num, den):
    return np.divide(num, den, out=np.zeros_like(num, dtype=np.float64), where=den != 0)


def ss_matrix_scores(confusion):
    confusion = np.asarray(confusion)
    assert confusion.shape[-2:] == (5,5)
    n = confusion.sum(axis=(-1,-2))
    tp = np.diagonal(confusion,axis1=-2,axis2=-1)
    lines = confusion.sum(axis=-1)
    cols = confusion.sum(axis=-2)
    no_padding = np.asarray(SS5_TO_SS3[:,None] == SS5_TO_SS3[None,:])
    combined = np.stack([confusion[..., SS5_TO_SS3==g, :].sum(axis=-2) for g in range(3)],axis=-2)
    merged = np.stack([combined[..., SS5_TO_SS3==g].sum(axis=-1) for g in range(3)],axis=-1)
    d3 = np.diagonal(merged,axis1=-2,axis2=-1)
    r3,c3 = merged.sum(-1),merged.sum(-2)
    return dict(
        Q5=divide(tp.sum(-1), n), SS5_F1=divide(2*tp,lines+cols).mean(axis=-1),
        Q3=divide((confusion*no_padding).sum(axis=(-1,-2)),n),
        SS3_F1=divide(2*d3,r3+c3).mean(axis=-1),
    )


def components(identifiers, lookup):
    groups = [lookup[x] for x in identifiers]
    names, inverse = np.unique(groups, return_inverse=True)
    assert len(names) and len(inverse)==len(identifiers) and len(identifiers)==len(set(identifiers))
    return names,inverse


def weights(n_components, draws=DRAWS, seed=DRAW_SEED, chunk=64):
    rng=np.random.default_rng(seed)
    for start in range(0,draws,chunk):
        size=min(chunk,draws-start)
        picked=rng.integers(0,n_components,size=(size,n_components),dtype=np.int32)
        indexed=picked.astype(np.int64)+np.arange(size,dtype=np.int64)[:,None]*n_components
        group_weights=np.bincount(indexed.ravel(),minlength=size*n_components).reshape(size,n_components)
        assert (group_weights.sum(axis=1)==n_components).all()
        yield group_weights


def summarize_bootstrap(replicates, wins):
    assert len(replicates)==DRAWS and np.isfinite(replicates).all()
    low, high=np.quantile(replicates,[.025,.975],method='linear')
    return dict(
        boot_ci95_low=float(low),boot_ci95_high=float(high),
        paired_target_win_rate=float(np.mean(wins>0)),
        paired_target_tie_rate=float(np.mean(wins==0)),
        bootstrap_fraction_positive=float(np.mean(replicates>0)),
        draws=DRAWS, draw_seed=DRAW_SEED,
    )


def bootstrap_contact(differences, identifiers, group_by_id):
    keys,index=components(identifiers,group_by_id)
    effects=np.asarray(differences,dtype=np.float64)
    assert effects.shape==(len(identifiers),) and np.isfinite(effects).all()
    sizes=np.bincount(index,minlength=len(keys))
    sums=np.bincount(index,weights=effects,minlength=len(keys))
    reps=np.concatenate([m@sums/(m@sizes) for m in weights(len(keys))])
    return dict(effect=fsum(map(float,effects))/len(effects), targets=len(identifiers), components=len(keys),
                **summarize_bootstrap(reps,effects))


def bootstrap_ss(lhs_counts,rhs_counts,identifiers,group_by_id,metric):
    names,index=components(identifiers,group_by_id)
    left=np.asarray(lhs_counts,dtype=np.int64)
    right=np.asarray(rhs_counts,dtype=np.int64)
    assert left.shape==right.shape==(len(identifiers),5,5)
    assert (left.sum(axis=2)==right.sum(axis=2)).all()
    assert (left.sum(axis=(1,2))>0).all()
    ltot=np.zeros((len(names),25),dtype=np.int64)
    rtot=np.zeros_like(ltot)
    np.add.at(ltot,index,left.reshape(-1,25))
    np.add.at(rtot,index,right.reshape(-1,25))
    batches=[]
    for w in weights(len(names)):
        ld=(w@ltot).reshape(-1,5,5)
        rd=(w@rtot).reshape(-1,5,5)
        batches.append(ss_matrix_scores(ld)[metric]-ss_matrix_scores(rd)[metric])
    actual=ss_matrix_scores(left.sum(axis=0))[metric]-ss_matrix_scores(right.sum(axis=0))[metric]
    target=ss_matrix_scores(left)[metric]-ss_matrix_scores(right)[metric]
    return dict(effect=float(actual), targets=len(identifiers), components=len(names),
                **summarize_bootstrap(np.concatenate(batches),target))
