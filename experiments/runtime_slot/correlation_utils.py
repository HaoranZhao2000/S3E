"""Image-cluster bootstrap statistics for identical-caption controls."""
import numpy as np

SEED = 20261025
B = 2000

def weighted_corr(x, y, w):
    total = w.sum()
    if total <= 0:
        return None
    xx = x - np.dot(w,x)/total
    yy = y - np.dot(w,y)/total
    denom = np.sqrt(np.dot(w,xx*xx)*np.dot(w,yy*yy))
    if denom <= 1e-20:
        return None
    return float(np.clip(np.dot(w,xx*yy)/denom,-1,1))


def rank_groups(x):
    return np.unique(np.asarray(x),return_inverse=True)[1]


def weighted_ranks(groups, w):
    counts = np.bincount(groups, weights=w)
    return (np.cumsum(counts)-.5*counts)[groups]


def weighted_spearman(gx, gy, w):
    return weighted_corr(weighted_ranks(gx,w),weighted_ranks(gy,w),w)


def ci(values):
    if not values:
        return None,None
    low, high = np.quantile(values,[.025,.975])
    return float(low),float(high)


def source_weights(inverse, n_clusters, rng):
    return rng.multinomial(n_clusters,np.full(n_clusters,1/n_clusters))[inverse].astype(float)


def correlation(x,y,clusters,iterations=B):
    x,y = np.asarray(x,float),np.asarray(y,float)
    _,inverse = np.unique(clusters,return_inverse=True)
    n = int(inverse.max())+1
    gx,gy=rank_groups(x),rank_groups(y)
    estimate=weighted_spearman(gx,gy,np.ones(len(x)))
    rng=np.random.default_rng(SEED)
    boot=[]
    for _ in range(iterations):
        value=weighted_spearman(gx,gy,source_weights(inverse,n,rng))
        if value is not None: boot.append(value)
    low,high=ci(boot)
    return dict(n_items=len(x),n_clusters=n,spearman=estimate,ci_low=low,ci_high=high,valid_bootstrap=len(boot))


def summarize_means(rows, fields, iterations=B):
    values=np.array([[float(r[f]) for f in fields] for r in rows])
    _,inverse=np.unique([r['cluster_id'] for r in rows],return_inverse=True)
    n=int(inverse.max())+1
    rng=np.random.default_rng(SEED)
    boot=[]
    for _ in range(iterations):
        w=source_weights(inverse,n,rng)
        boot.append(w@values/w.sum())
    bounds=np.quantile(boot,[.025,.975],axis=0)
    return values.mean(axis=0),bounds,n
