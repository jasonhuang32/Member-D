import unittest
from PIL import Image
from src.D5_model_comparison import read
from src.D5_model_config import *
from sklearn.metrics import f1_score

class D5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d=load_classification_dataset()
        cls.t=d[d.split=='train'].reset_index(drop=True)
        cls.o=read('classification_oof_predictions')
        cls.r=read('model_comparison').set_index('model')

    def test_folds(self):
        self.assertEqual(self.t.row_id.tolist(),self.o.row_id.tolist())
        self.assertEqual(self.t.oof_fold.tolist(),self.o.cv_fold.tolist())
        self.assertEqual(self.t[TARGET].tolist(),self.o.actual_deal_label.tolist())
        self.assertEqual(self.o.groupby('group_id').cv_fold.nunique().max(),1)
        for k in MODELS:
            for i,g in self.o.groupby('cv_fold'):
                self.assertAlmostEqual(f1_score(g.actual_deal_label,g[k.lower()+'_prediction'],average='macro'),
                                       self.r.loc[k,'fold_'+str(i)])

    def test_grid(self):
        for k,n in zip(KEYS,[24,48,48,54,40]):
            df=pd.read_csv(R/'grid_search'/f'D5_{k}_grid_search.csv')
            self.assertEqual(df.params.nunique(),n)
            self.assertEqual(df.mean_test_f1_macro.count(),n)
            self.assertAlmostEqual(df.mean_test_f1_macro.max(),self.r.loc[k,'cv_f1_macro'])
        self.assertEqual(len(read('class_weight_comparison')),68)

    def test_models(self):
        meta=json.loads((M/'D5_model_metadata.json').read_text())
        self.assertEqual(len(meta['models']),7)
        self.assertEqual(meta['best'],self.r.cv_f1_macro.idxmax())
        for file,item in meta['models'].items():
            model=joblib.load(M/file)
            cols=item['input_features']
            validate_features(cols)
            self.assertEqual(list(model.feature_names_in_),cols)
            self.assertEqual(len(model.predict(self.t[cols])),774)
            self.assertTrue(item['reload_verified'])
        for col in META_LOCAL:
            with self.assertRaises(ValueError):
                validate_features([col])

    def test_outputs(self):
        files=list(F.glob('D5_*.png'))
        self.assertEqual(len(files),9)
        for path in files:
            with Image.open(path) as im:
                self.assertAlmostEqual(im.info['dpi'][0],300,places=1)
                im.verify()
        self.assertEqual((R/'D5_model_training_report.md').read_text(encoding='utf8').count('## '),16)

META_LOCAL='row_id group_id split oof_fold price log_price predicted_price price_deviation deal_label_10 deal_label_15 deal_label_20'.split()
