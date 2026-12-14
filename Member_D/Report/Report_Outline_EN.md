# Planning prompts only | Do not submit or paraphrase

## 2.4 Methods — Deal Checker | about two pages

**Page 1 · Reference and labels.** What decision does a buyer face? Define A (listing MYR), P (positive estimated asking price), d = (A − P)/P. Why normalise by P? Explain how in-sample estimates could compress residuals. Distinguish C's fold markers from verified exclusion. Use T1. Identify the source and the positional join.

**Page 2 · Development and controls.** Sketch the 774/194 split, five group-disjoint training folds and prohibited fields. Contrast numeric median and categorical mode plus one-hot encoding. Standardise numeric inputs for KNN and SVM only. Compare A with B (omit year), then search settings. Why weight each class equally? Note the majority baseline, five candidates, 214 settings and seed 42. Record GB settings from the evidence notes. Specify the fixed split, folds, algorithm, features and hyperparameters for sensitivity. Change target bands and fit the alternatives separately. Avoid claiming fully nested validation.

## 3.2 Deal Checker Evaluation | about three pages

**Page 3 · Distribution and comparison.** F1 and T2. Separate all 968 from the 194 test cases. How often would always predicting Fair be correct? Contrast GB and SVM by CV mean and fold variation. Discuss the GB training gap. Use F2 only if space permits.

**Page 4 · Error patterns.** T3 and F3. Distinguish 11/33 from 11/24. Which direction of error risks false warnings? Which hides potential bargains? Acknowledge SVM’s test lead without changing selection. State whose holdout was verified.

**Page 5 · Sensitivity and use.** T4 and optionally F4. Compare majority share, baseline, accuracy, macro F1 and high-price recall. Which target changed? Why retain the initial 15% band? End with the difference between a direct rule and a learned approximation, the small high-price sample, dependence on C, and asking versus transaction prices. Coordinate limitations with E.
