from IPython.display import display
import time, numpy as np, pandas as pd, matplotlib.pyplot as plt, torch, torch.nn as nn
from ucimlrepo import fetch_ucirepo
from scipy.stats import wasserstein_distance
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import average_precision_score, f1_score, recall_score, precision_score
np.random.seed(42); torch.manual_seed(42)
ds = fetch_ucirepo(id=551)
df = ds.data.original if ds.data.original is not None else pd.concat([ds.data.features, ds.data.targets], axis=1)
df = df.copy(); df.columns = [c.upper() for c in df.columns]
COLS = ['AT','AP','AH','AFDP','GTEP','TIT','TAT','TEY','CDP','CO','NOX']
if 'YEAR' not in df:
    # Hypothèse : lignes en ordre chronologique, effectifs annuels des fichiers gt_2011 à gt_2015
    sizes = [7411,7628,7152,7158,7384]
    assert len(df) == sum(sizes), "Nombre de lignes inattendu : vérifier les données"
    df['YEAR'] = np.repeat(range(2011,2016), sizes)
print(df.shape, "| valeurs manquantes :", df[COLS].isna().sum().sum(), "| doublons :", df.duplicated().sum())
display(df[COLS].describe().T)
df[COLS].hist(bins=50, figsize=(14,9)); plt.tight_layout(); plt.show()
plt.figure(figsize=(8,6)); plt.imshow(df[COLS].corr(), cmap='coolwarm', vmin=-1, vmax=1)
plt.xticks(range(11), COLS, rotation=90); plt.yticks(range(11), COLS); plt.colorbar(); plt.title('Corrélations'); plt.show()
train, val, test = df[df.YEAR<=2013], df[df.YEAR==2014], df[df.YEAR==2015]
thr = train[['CO','NOX']].quantile(0.95)
label = lambda d: ((d.CO>thr.CO)|(d.NOX>thr.NOX)).astype(int).values
y_tr, y_va, y_te = label(train), label(val), label(test)
for n,y in [('train',y_tr),('val',y_va),('test',y_te)]: print(n, len(y), "critiques : %.1f %%" % (100*y.mean()))
# CO est très asymétrique : transformation log avant normalisation
def transform(d):
    a = d[COLS].copy(); a['CO'] = np.log1p(a['CO']); return a.values
sc = StandardScaler().fit(transform(train))
Xtr, Xva, Xte = (sc.transform(transform(d)).astype('float32') for d in (train,val,test))
X = torch.tensor(Xtr); C = torch.tensor(y_tr, dtype=torch.float32)[:,None]
# Tirage équilibré pour que les rares cas critiques soient appris
w = torch.tensor(np.where(y_tr==1, 0.5/y_tr.sum(), 0.5/(y_tr==0).sum()))
batch = lambda n=256: torch.multinomial(w, n, replacement=True)
D, Z = len(COLS), 8
def mlp(i,o,h=128): return nn.Sequential(nn.Linear(i,h), nn.LeakyReLU(0.2), nn.Linear(h,h), nn.LeakyReLU(0.2), nn.Linear(h,o))
enc, dec, BETA = mlp(D+1, 2*Z), mlp(Z+1, D), 0.1
opt = torch.optim.Adam(list(enc.parameters())+list(dec.parameters()), lr=1e-3)
hist_vae, t0 = [], time.time()
for it in range(4000):
    i = batch(); x, c = X[i], C[i]
    mu, logv = enc(torch.cat([x,c],1)).chunk(2,1)
    z = mu + torch.randn_like(mu)*torch.exp(0.5*logv)
    rec = ((dec(torch.cat([z,c],1))-x)**2).sum(1).mean()
    kl = -0.5*(1+logv-mu**2-logv.exp()).sum(1).mean()
    loss = rec + BETA*kl
    opt.zero_grad(); loss.backward(); opt.step(); hist_vae.append(loss.item())
t_vae = time.time()-t0
plt.plot(hist_vae); plt.title('Perte VAE'); plt.show()
G, Cr = mlp(Z+1, D), mlp(D+1, 1)
og = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5,0.9))
oc = torch.optim.Adam(Cr.parameters(), lr=2e-4, betas=(0.5,0.9))
hist_gan, t0 = [], time.time()
for it in range(4000):
    for _ in range(5):
        i = batch(); x, c = X[i], C[i]
        fake = G(torch.cat([torch.randn(len(x),Z),c],1)).detach()
        e = torch.rand(len(x),1); m = (e*x+(1-e)*fake).requires_grad_()
        grad = torch.autograd.grad(Cr(torch.cat([m,c],1)).sum(), m, create_graph=True)[0]
        lc = Cr(torch.cat([fake,c],1)).mean() - Cr(torch.cat([x,c],1)).mean() + 10*((grad.norm(2,1)-1)**2).mean()
        oc.zero_grad(); lc.backward(); oc.step()
    lg = -Cr(torch.cat([G(torch.cat([torch.randn(len(x),Z),c],1)), c],1)).mean()
    og.zero_grad(); lg.backward(); og.step(); hist_gan.append(lc.item())
t_gan = time.time()-t0
plt.plot(hist_gan); plt.title('Perte du critique'); plt.show()
def generate(net, n):
    with torch.no_grad(): return net(torch.cat([torch.randn(n,Z), torch.ones(n,1)],1)).numpy()
def inverse(a):
    r = pd.DataFrame(sc.inverse_transform(a), columns=COLS); r['CO'] = np.expm1(r['CO']); return r
N = int(y_tr.sum())
gen = {'VAE': generate(dec,N), 'GAN': generate(G,N)}
real = Xtr[y_tr==1]
nn_real = NearestNeighbors(n_neighbors=1).fit(real)
rows = {}
for name,g in gen.items():
    d_self = NearestNeighbors(n_neighbors=2).fit(g).kneighbors(g)[0][:,1]
    r = inverse(g)
    rows[name] = {
      'Wasserstein (train)': np.mean([wasserstein_distance(real[:,j],g[:,j]) for j in range(D)]),
      'Wasserstein (test)': np.mean([wasserstein_distance(Xte[y_te==1][:,j],g[:,j]) for j in range(D)]) if y_te.sum() else np.nan,
      'Écart de corrélation': np.abs(np.corrcoef(real.T)-np.corrcoef(g.T)).mean(),
      'Diversité (dist. au voisin)': d_self.mean(),
      'Couverture des cas réels': len(np.unique(nn_real.kneighbors(g)[1]))/N,
      'Hors plage physique (%)': 100*((r[COLS]<train[COLS].min())|(r[COLS]>train[COLS].max())).any(axis=1).mean(),
      'Réellement critiques (%)': 100*label(r).mean(),
      'Temps entraînement (s)': t_vae if name=='VAE' else t_gan}
display(pd.DataFrame(rows).round(3))
for col in ['CO','NOX','TIT','TEY']:
    plt.figure(figsize=(6,3))
    plt.hist(train[y_tr==1][col], bins=50, density=True, alpha=.4, label='Réel')
    for n,g in gen.items(): plt.hist(inverse(g)[col], bins=50, density=True, histtype='step', label=n)
    plt.title(col); plt.legend(); plt.show()
p = PCA(2).fit(Xtr); fig, ax = plt.subplots(1,2,figsize=(11,4), sharex=True, sharey=True)
for a,(n,g) in zip(ax,gen.items()):
    a.scatter(*p.transform(real).T, s=3, label='Réel'); a.scatter(*p.transform(g).T, s=3, alpha=.4, label=n); a.legend()
plt.show()
n_add = int((y_tr==0).sum()-y_tr.sum())
dup = real[np.random.choice(len(real), n_add)]
sets = {'Réel seul': None, 'Sur-échantillonnage': dup, '+ VAE': generate(dec,n_add), '+ GAN': generate(G,n_add)}
res = {}
for name, extra in sets.items():
    A, b = Xtr[:,:9], y_tr
    if extra is not None:
        A = np.vstack([A, extra[:,:9]]); b = np.r_[b, np.ones(len(extra))]
    scores = []
    for seed in range(3):
        clf = MLPClassifier((64,32), max_iter=60, early_stopping=True, random_state=seed).fit(A,b)
        pv, pt = clf.predict_proba(Xva[:,:9])[:,1], clf.predict_proba(Xte[:,:9])[:,1]
        s = max(np.linspace(.02,.98,49), key=lambda t: f1_score(y_va, pv>t, zero_division=0))
        scores.append([average_precision_score(y_te,pt), f1_score(y_te,pt>s), recall_score(y_te,pt>s), precision_score(y_te,pt>s, zero_division=0)])
    res[name] = np.mean(scores,0)
display(pd.DataFrame(res, index=['PR-AUC','F1','Rappel','Précision']).T.round(3))
