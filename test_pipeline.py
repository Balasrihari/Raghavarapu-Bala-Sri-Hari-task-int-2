import tempfile
from pathlib import Path
import unittest
import cv2
import numpy as np
import pandas as pd
from pipeline import preprocess, prepare, split_data, metrics_for

class PipelineTests(unittest.TestCase):
    def test_preprocess(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'fixture.png'; img=np.zeros((90,140,3),np.uint8); cv2.rectangle(img,(30,15),(110,75),(20,80,180),-1); cv2.imwrite(str(p),img)
            result=preprocess(p); self.assertEqual(result.shape,(224,224,3)); self.assertGreater(result[:,:,0].max(),result[:,:,2].max())
    def test_blank(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'blank.png'; cv2.imwrite(str(p),np.zeros((64,64,3),np.uint8))
            with self.assertRaises(ValueError): preprocess(p)
    def test_cleaning(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); img=np.full((80,80,3),100,np.uint8); cv2.imwrite(str(p/'a.png'),img); cv2.imwrite(str(p/'b.png'),img)
            pd.DataFrame({'id_code':['a','b','missing','a','invalid'],'diagnosis':[0,0,1,0,8]}).to_csv(p/'train.csv',index=False)
            df=prepare(p/'train.csv',p,p/'out'); self.assertEqual(len(df),1); self.assertEqual(len(pd.read_csv(p/'out/rejected_rows.csv')),4)
    def test_split(self):
        df=pd.DataFrame({'id_code':[str(i) for i in range(100)],'sha256':[str(i) for i in range(100)],'pixel_sha256':[str(i) for i in range(100)],'diagnosis':np.repeat(range(5),20)})
        a,b,c=split_data(df); self.assertEqual([len(a),len(b),len(c)],[70,15,15]); self.assertFalse(set(a.id_code)&set(c.id_code))
    def test_metrics(self):
        y=np.arange(5); m,r,cm=metrics_for(y,np.eye(5)); self.assertEqual(m['macro_f1'],1); self.assertEqual(m['any_dr_roc_auc'],1); self.assertEqual(cm.trace(),5)
    def test_invalid_probs(self):
        with self.assertRaises(ValueError): metrics_for(np.arange(5),np.ones((5,5)))
if __name__=='__main__': unittest.main()
