"""Ek kontrol (kilitli DEĞİL; gelecek çalışma önerisi): HE yerine log dönüşümü ya da
"Gaussian sonra HE" kullanılsaydı geometrik dönüşüm / bulanıklık altında ne olurdu?
Çalıştırma: python -m src.course_alt_check   Çıktı: results/course/fix_check.csv
"""
import json, copy, cv2, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from .course_eval import run_ext, _matrix, INTERP, all_frames
from .pipeline import read_image, to_uint8
from .robust_eval import detection_tp, n_cells, perturb
from .config import data_root
from .config import PROJECT_ROOT, RESULTS_DIR
J=json.load(open(PROJECT_ROOT/'final_pipeline.json')); fin=J['pipeline']
alts={'Kilitli (HE)':fin,
 'Log dönüşümü':dict(copy.deepcopy(fin),intensity={'method':'log'}),
 'HE, Gaussian sonrası':None}
T=[('orijinal','none',0,'çift doğrusal'),('döndürme 30','rotate',30,'çift doğrusal'),('öteleme','translate',1,'çift doğrusal'),('ölçek 1.25','scale',1.25,'çift doğrusal'),('bulanıklık σ=1','blur',1,'')]
def run_he_after(im):
    c=copy.deepcopy(fin); c['intensity']={'method':'none'}
    x=cv2.GaussianBlur(to_uint8(im),(15,15),0); x=cv2.equalizeHist(x)
    c['filter']={'method':'none'}; return run_ext(x,c)
def job(a):
    seq,f=a; im=to_uint8(read_image(f'{seq}/t{f:03d}.tif'))
    tra=cv2.imread(str(data_root()/f'{seq}_GT'/'TRA'/f'man_track{f:03d}.tif'),-1)
    out=[]
    for name,k,v,it in T:
        if k=='blur':
            x=perturb(im,'blur',1,None); t=tra.astype(np.int64)
        else:
            M,s=_matrix(k,v,im.shape); x=cv2.warpAffine(im,M,s,flags=INTERP[it]); t=cv2.warpAffine(tra.astype(np.float32),M,s,flags=cv2.INTER_NEAREST).astype(np.int64)
        pix=np.nonzero(t); mk=(pix,t[pix]); ref=n_cells(mk)
        for an,cfg in alts.items():
            c,lab=run_he_after(x) if cfg is None else run_ext(x,cfg)
            out.append(dict(T=name,alt=an,err=abs(c-ref),tp=detection_tp(lab,mk),pred=c,ref=ref))
    return out
def main():
    fr=all_frames(); fr=fr[fr.group.isin(['unseen','test'])&(fr.frame%2==0)]
    with ProcessPoolExecutor(4) as ex: res=[x for c in ex.map(job,list(zip(fr.sequence,fr.frame))) for x in c]
    d=pd.DataFrame(res)
    g=d.groupby(['alt','T'],sort=False).apply(lambda x: pd.Series(dict(MAE=x.err.mean(),F1=2*x.tp.sum()/(x.pred.sum()+x.ref.sum())))).reset_index()
    print(g.pivot(index='alt',columns='T',values='MAE').round(2).to_string()); print(g.pivot(index='alt',columns='T',values='F1').round(3).to_string())
    g.to_csv(RESULTS_DIR/'course'/'fix_check.csv',index=False)


if __name__ == '__main__':
    main()
