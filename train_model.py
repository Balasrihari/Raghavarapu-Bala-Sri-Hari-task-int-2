"""Train and evaluate an educational image classifier. Run from project root."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import roc_curve
from pipeline import LABELS,SIZE,SEED,prepare,split_data,preprocess,metrics_for


def run(epochs=8, fine_epochs=4, batch_size=16, out='outputs'):
    import tensorflow as tf
    from tensorflow import keras
    tf.keras.utils.set_random_seed(SEED)
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    df=prepare(output_dir=out)
    train,val,test=split_data(df)
    for name,part in [('train',train),('validation',val),('test',test)]:
        part.to_csv(out/f'{name}_manifest.csv',index=False)
    counts=pd.DataFrame({name:part.diagnosis.value_counts().reindex(range(5),fill_value=0) for name,part in [('Train',train),('Validation',val),('Test',test)]})
    counts.index=LABELS
    ax=counts.plot.bar(rot=20,title='Grade distribution by split'); ax.set_ylabel('Images'); plt.tight_layout(); plt.savefig(out/'01_class_distribution.png',dpi=150); plt.close()
    def dataset(part,shuffle=False):
        def load(path,label):
            def py(p): return preprocess(p.numpy().decode('utf-8')).astype(np.float32)
            img=tf.py_function(py,[path],Tout=tf.float32); img.set_shape((SIZE,SIZE,3))
            return img,label
        ds=tf.data.Dataset.from_tensor_slices((part.path.astype(str).tolist(),part.diagnosis.to_numpy(np.int32)))
        if shuffle: ds=ds.shuffle(len(part),seed=SEED,reshuffle_each_iteration=True)
        return ds.map(load,num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    tr,va,te=dataset(train,True),dataset(val),dataset(test)
    weights=dict(enumerate(compute_class_weight('balanced',classes=np.arange(5),y=train.diagnosis)))
    weights={int(k):float(v) for k,v in weights.items()}
    base=keras.applications.MobileNetV2(input_shape=(SIZE,SIZE,3),include_top=False,weights='imagenet')
    base.trainable=False
    inputs=keras.Input((SIZE,SIZE,3))
    aug=keras.Sequential([keras.layers.RandomFlip('horizontal'),keras.layers.RandomRotation(.035,fill_mode='constant'),keras.layers.RandomContrast(.1)],name='train_augmentation')
    x=aug(inputs); x=keras.layers.Rescaling(1./127.5,offset=-1)(x)
    x=base(x,training=False); x=keras.layers.GlobalAveragePooling2D()(x); x=keras.layers.Dropout(.25)(x)
    outputs=keras.layers.Dense(5,activation='softmax')(x)
    model=keras.Model(inputs,outputs)
    def fit(stage,lr,n):
        model.compile(optimizer=keras.optimizers.Adam(lr),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
        callback=keras.callbacks.EarlyStopping(monitor='val_loss',patience=3,restore_best_weights=True)
        h=model.fit(tr,validation_data=va,epochs=n,class_weight=weights,callbacks=[callback],verbose=1)
        hist=pd.DataFrame(h.history); hist['stage']=stage; return hist
    h1=fit('frozen',1e-3,epochs); frozen_weights=model.get_weights(); frozen_loss=model.evaluate(va,verbose=0)[0]
    histories=[h1]; chosen='frozen'
    if fine_epochs:
        base.trainable=True
        for l in base.layers[:-30]: l.trainable=False
        for l in base.layers:
            if isinstance(l,keras.layers.BatchNormalization): l.trainable=False
        histories.append(fit('fine-tuned',1e-5,fine_epochs))
        if model.evaluate(va,verbose=0)[0] > frozen_loss: model.set_weights(frozen_weights)
        else: chosen='fine-tuned'
    history=pd.concat(histories,ignore_index=True); history.to_csv(out/'training_history.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,key in zip(axs,['loss','accuracy']):
        ax.plot(history[key],label='Train'); ax.plot(history['val_'+key],label='Validation'); ax.set_title(key.capitalize()); ax.set_xlabel('Epoch (zero-based)'); ax.legend()
    fig.tight_layout(); fig.savefig(out/'02_training_curves.png',dpi=150); plt.close(fig)
    # Held-out test set used only after model selection. Fixed threshold for binary metric.
    probs=model.predict(te,verbose=1); y=test.diagnosis.to_numpy(); metrics,report,cm=metrics_for(y,probs)
    metrics['selected_stage']=chosen; metrics['test_images']=len(test)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); report.to_csv(out/'classification_report.csv')
    fig,ax=plt.subplots(figsize=(7,6)); sns.heatmap(cm,annot=True,fmt='d',xticklabels=LABELS,yticklabels=LABELS,ax=ax,cmap='Blues'); ax.set(xlabel='Predicted grade',ylabel='Dataset grade',title='Held-out image confusion matrix'); fig.tight_layout(); fig.savefig(out/'03_confusion_matrix.png',dpi=150); plt.close(fig)
    ax=report.loc[LABELS,['precision','recall','f1-score']].plot.bar(rot=20,ylim=(0,1),title='Per-grade metrics'); plt.tight_layout(); plt.savefig(out/'04_class_metrics.png',dpi=150); plt.close()
    fpr,tpr,_=roc_curve(y>0,probs[:,1:].sum(axis=1)); plt.figure(); plt.plot(fpr,tpr,label=f"AUC={metrics['any_dr_roc_auc']:.3f}"); plt.plot([0,1],[0,1],'--'); plt.xlabel('False positive rate'); plt.ylabel('True positive rate'); plt.title('Any DR vs no DR (research only)'); plt.legend(); plt.tight_layout(); plt.savefig(out/'05_roc_curve.png',dpi=150); plt.close()
    pred=probs.argmax(axis=1); frame=pd.DataFrame({'id_code':test.id_code,'dataset_grade':y,'predicted_grade':pred}); frame.to_csv(out/'test_predictions.csv',index=False)
    model.save(out/'retinopathy_model.keras')
    (out/'insights.txt').write_text(f"Held-out image-level evaluation, not clinical validation. Selected stage: {chosen}. Accuracy {metrics['accuracy']:.3f}; macro F1 {metrics['macro_f1']:.3f}; weighted F1 {metrics['weighted_f1']:.3f}; QWK {metrics['quadratic_weighted_kappa']:.3f}. Lowest recall grade: {report.loc[LABELS,'recall'].idxmin()}. Exact duplicates removed; patient overlap and near-duplicates cannot be ruled out. No external clinical validation. Do not use for diagnosis.")
    print(json.dumps(metrics,indent=2)); return metrics,report

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=8); p.add_argument('--fine-epochs',type=int,default=4); p.add_argument('--batch-size',type=int,default=16); a=p.parse_args(); run(a.epochs,a.fine_epochs,a.batch_size)
