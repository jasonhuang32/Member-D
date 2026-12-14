import unittest
import numpy as np
from scipy.sparse import isspmatrix_csr
from src import D4_preprocessing as p


class D4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = p.load_classification_dataset()
        cls.t = cls.d[cls.d.split == 'train']

    def test_unknown(self):
        for key in 'ABC':
            num,cat = p.get_feature_columns(key)
            x = self.t[num+cat]
            sample = x.iloc[:1].copy()
            for c in cat:
                sample[c] = 'Unseen_' + c
                self.assertFalse(x[c].isin(sample[c]).any())
            for scale in (True,False):
                proc = p.build_preprocessor(num,cat,scale).fit(x)
                z = proc.transform(sample)
                self.assertTrue(isspmatrix_csr(z))
                self.assertEqual(z[:,len(num):].nnz,0)
                self.assertEqual(z.shape[1],len(p.feature_names(proc,num,cat)))

    def test_reject(self):
        for c in p.META+p.AUDIT+p.TARGET+['price','log_price']:
            with self.assertRaises(ValueError):
                p.build_preprocessor(p.NUM+[c],p.CAT)

    def test_targets(self):
        for key in 'ABC':
            for k in (10,15,20):
                x,v,y,w,g = p.split_by_existing_partition(self.d,key,k)
                self.assertTrue(y.equals(self.t[f'deal_label_{k}']))
                self.assertTrue(g.equals(self.t.group_id))
                self.assertTrue(v.index.equals(w.index) and x.index.equals(y.index))
                self.assertEqual(len(x)+len(v),len(self.d))

    def test_fold_fit(self):
        for a,b in p.build_cv_strategy(self.t).split():
            fit,val = self.t.iloc[a],self.t.iloc[b]
            self.assertFalse(set(fit.group_id)&set(val.group_id))
            for key in 'ABC':
                num,cat = p.get_feature_columns(key)
                for scale in (True,False):
                    proc = p.build_preprocessor(num,cat,scale)
                    self.assertFalse(hasattr(proc,'transformers_'))
                    proc.fit(fit[num+cat])
                    branch = proc.named_transformers_
                    np.testing.assert_allclose(branch['num']['impute'].statistics_,fit[num].median())
                    if scale:
                        np.testing.assert_allclose(branch['num']['scale'].mean_,fit[num].mean())
                    for c,levels,mode in zip(cat,branch['cat']['encode'].categories_,
                                             branch['cat']['impute'].statistics_):
                        self.assertEqual(set(levels),set(fit[c]))
                        self.assertIn(mode,fit[c].mode().values)
                    z = proc.transform(val[num+cat])
                    self.assertTrue(np.isfinite(z.data).all())


if __name__ == '__main__':
    unittest.main()
