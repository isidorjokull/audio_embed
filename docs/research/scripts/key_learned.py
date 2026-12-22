"""Key profiles learnt from the user's own file names, against Essentia as keys.py uses it. Tried on 2026-12-22, not used.

Pitch-class profiles (whole passage, bass, middle, start, end) and Essentia's answer go into one small
transposition-proof model with weights for major and minor, trained on files of at least 4 s with a key in
their name and tested on packs it never saw. Prints how often the whole key is right among the surest files,
today and learnt, with a range from resampling whole packs. Reads the index and the audio only.

Usage: uv run --with scipy python docs/research/scripts/key_learned.py data/index.db
"""
import os
import re
import sqlite3
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from audio_embed import audio, keys

SR = 48000
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def root(key):
    return NAMES.index(keys.spelled(key).removesuffix("m"))


def pack(path):
    """The folder two up, or the whole Ableton pack: files of one pack are never split between training and testing."""
    return path.split("/Ableton Folder Info")[0] if "Ableton Folder Info" in path else os.path.dirname(os.path.dirname(path))


def chroma_parts(x,sr=SR,seconds=60):
    x=x[:seconds*sr]; n=int(2**np.ceil(np.log2(.68*sr))); hop=n//4
    if len(x)<n: x=np.pad(x,(0,n-len(x)))
    st=np.arange(0,len(x)-n+1,hop)
    if len(st)>240: st=st[np.linspace(0,len(st)-1,240).astype(int)]
    win=np.hanning(n).astype(np.float32); hi=int(2200*n/sr)
    M=np.abs(np.fft.rfft(np.stack([x[s:s+n] for s in st])*win,axis=1)[:,:hi+2])
    a,b,c=M[:,:-2],M[:,1:-1],M[:,2:]
    pk=(b>a)&(b>=c)&(b>1e-3*M.max(1,keepdims=True)+1e-9)
    f,k=np.nonzero(pk); la,lb,lc=(np.log(z[f,k]+1e-12) for z in(a,b,c))
    d=.5*(la-lc)/(la-2*lb+lc-1e-12); hz=(k+1+np.clip(d,-.5,.5))*sr/n
    ok=hz>27; f,hz,m=f[ok],hz[ok],b[f[ok],k[ok]]
    p=69+12*np.log2(hz/440)
    w=np.sqrt(m); det=np.angle((w*np.exp(2j*np.pi*p)).sum())/(2*np.pi)
    out=[]
    for lo,up in((100,2200),(27,180),(180,600)):
        s=(hz>=lo)&(hz<up); C=np.zeros((len(st),12))
        q=p[s]-det; r=np.round(q); g=w[s]*np.cos(np.pi*(q-r))**2
        np.add.at(C,(f[s],r.astype(int)%12),g); out.append(C)
    H,B,Mid=out
    T=len(st); nz=lambda v:v/(v.sum()+1e-9)
    # strongest low partial: the note of a kick or an 808
    s=(hz<400); low=np.zeros(12)
    if s.any(): j=np.argmax(m[s]); low[int(np.round(p[s][j]-det))%12]=1
    return np.stack([nz(H.sum(0)),nz(B.sum(0)),nz(Mid.sum(0)),nz(H[:max(1,T//8)].sum(0)),nz(H[-max(1,T//8):].sum(0)),nz(B[:max(1,T//8)].sum(0)),low]),float(det)


def measure(job):
    path, label = job
    try:
        x = audio.decode(Path(path), SR, 60)
    except RuntimeError:
        return None
    now = keys.estimate(x, SR)
    return (path, label, now, chroma_parts(x)[0]) if now else None


def features(profiles, now):
    heard = np.zeros((2, 12))
    heard[int(now[0].endswith("m")), root(now[0])] = now[1]
    f = np.concatenate([np.sqrt(profiles), heard])
    return np.stack([np.roll(f, -k, axis=1) for k in range(12)]).reshape(12, -1)


def fit(Z, y, minor, l2=0.02):
    from scipy.optimize import minimize

    n, _, d = Z.shape
    mask = np.zeros((n, 12, 2))
    mask[np.arange(n), y, 1] = 1
    mask[np.arange(n), y, 0] = ~minor  # "F#" in a name may be either mode

    def loss(t):
        s = Z @ t[:-1].reshape(2, d).T + np.array([0, t[-1]])
        e = np.exp(s - s.max((1, 2), keepdims=True))
        p = e / e.sum((1, 2), keepdims=True)
        q = e * mask / (e * mask).sum((1, 2), keepdims=True)
        g = (p - q) / n
        return (-np.log((p * mask).sum((1, 2))).mean() + l2 * (t[:-1] ** 2).sum() / 2,
                np.r_[np.einsum("nkm,nkd->md", g, Z).ravel() + l2 * t[:-1], g[:, :, 1].sum()])

    return minimize(loss, np.zeros(2 * d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 200}).x


if __name__ == "__main__":
    db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
    rows = db.execute("""SELECT f.path, MIN(l.value), COUNT(*) FROM labels l JOIN files f ON f.id = l.file_id
                         WHERE l.kind = 'key' AND (SELECT MAX(duration_s) FROM indexed i WHERE i.file_id = f.id) >= 4
                         GROUP BY f.id""").fetchall()
    with Pool(8) as pool:
        files = [r for r in pool.imap(measure, [(p, v) for p, v, n in rows if n == 1 and audio.is_local(p)], chunksize=8) if r]
    y = np.array([root(label) for _, label, _, _ in files])
    minor = np.array([label.endswith("m") for _, label, _, _ in files])
    states_mode = minor | np.array([bool(re.search("maj", os.path.basename(p), re.I)) for p, _, _, _ in files])
    Z = np.stack([features(profiles, now) for _, _, now, profiles in files])
    # Packs that share a file (same name) count as one pack, so a copy is never tested on.
    group, first = {}, {}

    def top(p):
        while group.setdefault(p, p) != p:
            p = group[p]
        return p

    for path, *_ in files:
        p = top(pack(path))
        group[p] = top(first.setdefault(os.path.basename(path), p))
    packs = np.array([top(pack(path)) for path, *_ in files])
    names = sorted(set(packs))
    np.random.default_rng(1).shuffle(names)
    fold = np.array([names.index(p) % 6 for p in packs])
    P = np.zeros((len(files), 24))
    for k in range(6):
        t = fit(Z[fold != k], y[fold != k], minor[fold != k])
        s = (Z[fold == k] @ t[:-1].reshape(2, -1).T + np.array([0, t[-1]])).reshape(-1, 24)
        P[fold == k] = np.exp(s - s.max(1, keepdims=True)) / np.exp(s - s.max(1, keepdims=True)).sum(1, keepdims=True)

    learnt = (P.argmax(1) // 2 == y) & ((P.argmax(1) % 2 == 1) == minor)
    today = np.array([root(now[0]) == y[i] and now[0].endswith("m") == minor[i] for i, (_, _, now, _) in enumerate(files)])
    sure_today = np.array([now[1] >= keys.SURE for _, _, now, _ in files])
    sure_learnt = P.max(1) >= np.quantile(P.max(1)[states_mode], 1 - sure_today[states_mode].mean())
    at = {p: np.flatnonzero((packs == p) & states_mode) for p in names if ((packs == p) & states_mode).any()}
    rng, gains = np.random.default_rng(5), []
    for _ in range(2000):
        i = np.concatenate([at[p] for p in rng.choice(list(at), len(at))])
        gains.append(learnt[i][sure_learnt[i]].mean() - today[i][sure_today[i]].mean())
    kept = states_mode & sure_today, states_mode & sure_learnt
    print(f"{states_mode.sum()} files that state major or minor, {len(at)} packs; the surest {sure_today[states_mode].mean():.0%} of each")
    print(f"whole key right: today {today[kept[0]].mean():.0%}, learnt {learnt[kept[1]].mean():.0%},"
          f" gain {np.mean(gains):+.0%} (95% {np.quantile(gains, 0.025):+.0%} to {np.quantile(gains, 0.975):+.0%})")
