# 内部事实索引 | 英文图表题意供自行拟题

编号限 D 内部。与 C 共用 2.4，交 E 按全组出现顺序编号。路径以原 Member_D/results 为准。U/F/O 顺序固定为 Underpriced、Fair、Overpriced。表格保留六位小数，正文自行按未舍入值取四位。

| 编号 | English caption cue | 核对来源及口径 |
|---|---|---|
| T1 | Reference labels and split counts at ±15% | D2_split_class_distribution.csv、D2_label_generation_report.md。d=(挂牌−估价)/估价，P>0，端点含在 Fair |
| T2 | Five-fold selection and held-out classification scores at ±15% | D5_model_comparison.csv 与 D6_test_model_comparison.csv 按 model 合并。train 是各折训练均值，SD 是折间波动 |
| T3 | Class-wise results for the CV-selected gradient boosting classifier | D6_best_model_classification_report.csv 前三行。support 为参考数，predicted 为预测数 |
| T4 | Label counts and classifier performance across tolerance bands | D7_threshold_summary.csv。前三类计数为全体，test_high 指测试集 Overpriced |
| F1 | Distribution of reference labels across 968 listings at ±15% | D2_class_distribution.csv，2520 × 1470，柱上为挂牌记录数及占比 |
| F2 | Macro F1 on training folds, validation folds and the D-stage holdout | D6_generalisation_comparison.csv，3034 × 1655。图示两位小数掩盖 GB 与 SVM 的微小差异，选模看 T2 |
| F3 | Gradient boosting confusion matrix at ±15% on 194 held-out listings | D6_confusion_matrices.csv，2014 × 1654。行参考，列预测，原始计数 |
| F4 | Test accuracy, macro F1 and weighted F1 by tolerance band | D7_threshold_summary.csv，2400 × 1470。三档共用车辆，参考答案变化 |

四图约 300 dpi。五页排版优先 T1–T4、F1 和 F3。F2 可用于解释训练差距，F4 可用于展示，版面紧张时先移出这两张。F2–F4 保留原有暂定标识。

## 数字核对

- T1 全体 261/519/188，训练 205/405/164，测试 56/114/24。多数类测试准确率 58.76%，Macro F1 0.2468。
- D5_selected_feature_sets.json 与 D5_best_hyperparameters.json。GB、RF 用 A，DT、KNN、SVM 用 B。GB 200 stages，depth 3，learning rate 0.1，subsample 0.8。CV Macro F1 0.5738 ± 0.0415，SVM 0.5714 ± 0.0531。差 0.0024 无显著性结论。GB 训练 0.9529，差距 0.3791。五折均值与合并 OOF 分数不能混用。
- GB 测试正确 125，错误 69。U 行 32/22/2，F 行 12/82/20，O 行 2/11/11。65 项涉及 Fair，4 项跨越两端。高价误报 22 个，其中 Fair 20 个。SVM 测试正确 132。测试只用于描述。
- T4 高价命中依次 24/34、11/24、5/20。20% 下多数类准确率已达 70.10%，GB 为 72.68%。10% 测试 Macro F1 最高，15% CV 均值最高。不能按同一目标解释三档差异。
- 资料来源线索为 AIT201(2).pdf p.1 的 [Malaysia Resale Carlist](https://www.kaggle.com/datasets/tanshihjen/malaysia-resale-carlist/data)，由 A 核对引用及授权。与 C 统一估价模型描述。
