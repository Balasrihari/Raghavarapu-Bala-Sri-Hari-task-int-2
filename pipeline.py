"""Educational APTOS data preparation; no clinical use."""
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, cohen_kappa_score, roc_auc_score,
                             recall_score, precision_score)

LABELS = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative']
SIZE = 224
SEED = 42


def preprocess(path):
    """Decode, remove dark border conservatively, pad to square, resize, RGB."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None or min(bgr.shape[:2]) < 32:
        raise ValueError(f'Unreadable or too small: {path}')
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = (gray > 12).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        raise ValueError(f'No visible field: {path}')
    x, y, w, h, area = stats[1 + np.argmax(stats[1:, 4])]
    if area < .05 * gray.size or min(w, h) < 32:
        raise ValueError(f'Insufficient visible field: {path}')
    # Keep a margin around the largest visible component.
    m = max(2, int(.02 * max(w, h)))
    crop = bgr[max(0,y-m):min(bgr.shape[0],y+h+m), max(0,x-m):min(bgr.shape[1],x+w+m)]
    h, w = crop.shape[:2]
    s = max(h,w)
    square = cv2.copyMakeBorder(crop, (s-h)//2, s-h-(s-h)//2, (s-w)//2, s-w-(s-w)//2, cv2.BORDER_CONSTANT, value=(0,0,0))
    return cv2.cvtColor(cv2.resize(square, (SIZE,SIZE), interpolation=cv2.INTER_AREA if s>SIZE else cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)


def prepare(csv_path='data/train.csv', image_dir='data/train_images', output_dir='outputs'):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(csv_path, dtype={'id_code':str})
    if not {'id_code','diagnosis'} <= set(raw.columns):
        raise ValueError('CSV must contain id_code and diagnosis')
    records=[]; rejected=[]
    image_dir = Path(image_dir)
    for r in raw[['id_code','diagnosis']].itertuples(index=False):
        name = r.id_code
        if pd.isna(name) or not str(name).strip() or Path(str(name)).name != str(name):
            rejected.append((str(name),'invalid_id')); continue
        try:
            grade = float(r.diagnosis)
            if not np.isfinite(grade) or grade not in range(5): raise ValueError()
        except (ValueError,TypeError):
            rejected.append((name,'invalid_label')); continue
        path = image_dir / f'{name}.png'
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            pixels = preprocess(path)
            # Also catch identical preprocessed images with differing file metadata.
            pixel_digest = hashlib.sha256(pixels.tobytes()).hexdigest()
        except (OSError,ValueError,cv2.error):
            rejected.append((name,'missing_or_invalid_image')); continue
        records.append((name,int(grade),str(path),digest,pixel_digest))
    df=pd.DataFrame(records,columns=['id_code','diagnosis','path','sha256','pixel_sha256'])
    # Remove all conflicting labels across exact file / pixel / ID duplicates.
    bad=set()
    for col in ['id_code','sha256','pixel_sha256']:
        conflict=df.groupby(col)['diagnosis'].transform('nunique') > 1
        bad.update(df.index[conflict])
    for idx in sorted(bad): rejected.append((df.loc[idx,'id_code'],'conflicting_duplicate'))
    df=df.drop(index=list(bad))
    for col in ['id_code','sha256','pixel_sha256']:
        duplicates=df.duplicated(col)
        rejected.extend((x,'duplicate_'+col) for x in df.loc[duplicates,'id_code'])
        df=df.loc[~duplicates].copy()
    df=df.reset_index(drop=True)
    pd.DataFrame(rejected,columns=['id_code','reason']).to_csv(output_dir/'rejected_rows.csv',index=False)
    (output_dir/'cleaning_log.json').write_text(json.dumps({'raw':len(raw),'retained':len(df),'rejected':len(rejected),'class_counts':{str(k):int(v) for k,v in df.diagnosis.value_counts().items()}},indent=2))
    if df.empty: raise ValueError('No valid images. Check the dataset folder.')
    return df


def split_data(df):
    """Image-level 70/15/15 stratified split; patient IDs unavailable in APTOS."""
    if set(df.diagnosis) != set(range(5)) or df.diagnosis.value_counts().min()< 10:
        raise ValueError('At least 10 cleaned images of each grade required for this split.')
    train, temp=train_test_split(df,test_size=.30,random_state=SEED,stratify=df.diagnosis)
    val,test=train_test_split(temp,test_size=.5,random_state=SEED,stratify=temp.diagnosis)
    parts=[x.reset_index(drop=True) for x in [train,val,test]]
    for p in parts:
        if set(p.diagnosis)!=set(range(5)): raise ValueError('A split lost a grade; add data.')
    for col in ['id_code','sha256','pixel_sha256']:
        sets=[set(p[col]) for p in parts]
        assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    return parts


def metrics_for(y, probs):
    y=np.asarray(y,dtype=int); probs=np.asarray(probs,dtype=float)
    if probs.shape != (len(y),5) or not np.isfinite(probs).all() or (probs<0).any() or not np.allclose(probs.sum(axis=1),1,atol=1e-4):
        raise ValueError('Expected five finite probabilities per image summing to one')
    pred=probs.argmax(axis=1)
    report=classification_report(y,pred,labels=list(range(5)),target_names=LABELS,output_dict=True,zero_division=0)
    binary=(y>0).astype(int); binary_score=probs[:,1:].sum(axis=1); binary_pred=(binary_score>=.5).astype(int)
    metrics={'accuracy':float(accuracy_score(y,pred)), 'macro_f1':float(f1_score(y,pred,labels=list(range(5)),average='macro',zero_division=0)), 'weighted_f1':float(f1_score(y,pred,average='weighted',zero_division=0)), 'quadratic_weighted_kappa':float(cohen_kappa_score(y,pred,labels=list(range(5)),weights='quadratic')), 'any_dr_roc_auc':float(roc_auc_score(binary,binary_score)), 'any_dr_recall':float(recall_score(binary,binary_pred,zero_division=0)), 'any_dr_precision':float(precision_score(binary,binary_pred,zero_division=0))}
    return metrics, pd.DataFrame(report).T, confusion_matrix(y,pred,labels=list(range(5)))
