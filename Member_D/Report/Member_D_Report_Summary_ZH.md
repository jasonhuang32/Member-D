# D9｜Deal Checker 参考稿说明

HUANG BOWEN · AIT2509019 · AIT201

**仅供个人核对。** 课程说明第 2 页禁止提交 AI 生成的材料，包括复制或改写。请以个人独立完成的原稿和实验记录为准。分工文件第 4 页说明 D 的任务，第 24 页仅有 References 标题，故暂用数字引文和 D 系列图表编号。

## 论证逻辑

第 1–2 页（2.4）从买家判断挂牌价 A 是否合理出发，以 C 的估价 P 计算 d = (A − P) / P。默认将闭区间 [−0.15, 0.15] 标为 Fair。用训练集折外估价生成标签，按车辆组隔离数据，在折内完成预处理，以五折平均 Macro F1 选择分类器及参数。第 3–5 页（3.2）从类别不平衡解释选模指标，再用保留测试集、逐类表现、误判方向及三种阈值的对照限定应用结论。

## 核心发现与证据

下表 CSV 均在 Member_D/results。正文表 D1–D4 对应 Member_D_Final/Tables 的 T1–T4，使用原始精度取舍。图 D1–D3 分别采用 Member_D_Final/Figures 的 Fig1、Fig3、Fig4。

| 图表 | 结论 | 实验依据 |
|---|---|---|
| 表 D1、图 D1 类别分布 | 训练 774 条、测试 194 条。默认低价、合理、高价分别为 261、519、188 条。 | D2_split_class_distribution.csv |
| 表 D2 模型比较 | GB 验证 Macro F1 为 0.5738，略高于 SVM 的 0.5714。GB 训练与验证相差 0.3791，有过拟合风险。SVM 测试 0.6304 高于 GB 的 0.5765，保留原选模决定。 | D5_model_comparison.csv、D6_test_model_comparison.csv |
| 表 D3、图 D2 逐类指标与混淆矩阵 | GB 判对 125/194，准确率 64.43%，宏平均精确率 0.5807、召回率 0.5830。高价提醒仅 11/33 符合规则，参考高价中识别出 11/24。69 次错误中 65 次涉及 Fair。 | D6_best_model_classification_report.csv、D6_confusion_matrices.csv |
| 第 4 页误差分析 | 距边界不超过 2 个百分点时错 13/22，超过 10 个百分点时仍错 35/104。按组重采样 2,000 次，测试 Macro F1 的 95% 区间为 0.4932–0.6533。 | D6_boundary_error_analysis.csv、D6_bootstrap_confidence_intervals.csv |
| 表 D4、图 D3 阈值敏感性 | ±10% 测试 Macro F1 最高（0.6100）。±20% 准确率为 72.68%，全判 Fair 已有 70.10%，高价仅找出 5/20。±15% 是预设主方案，商业最优阈值尚未知。 | D7_threshold_summary.csv、D7_threshold_test_predictions.csv |

## 未解决的问题

- Member_D/audit 中的 oof_prediction_audit.md 和 test_independence_audit.md 显示，194 条测试估价可复现，训练集五折回归拟合记录及上游调参历史未齐，无法完全核实折外来源或排除上游提前使用测试集。分类验证未嵌套回归训练。三种阈值共用同一测试集。
- cars_final 按 2024 年计算车龄，cars_features 按 2026 年计算，车型字段也有差异。应用端需与训练口径一致。位置编号和分组无法完全确认挂牌身份。
- 两种价格都已知时可直接套用公式。分类器只近似该规则，不能证明成交价值。默认测试集只有 24 条高价参考样本，跨时期表现未知。

PDF 已逐页检查。已核对两份文件的正文、公式、表格、插图及引文，复算 2,904 个标签与六个模型、三种阈值的测试 Macro F1。Word 已设置四处分页，未能在本机 Word 中直接渲染核验。未重新训练或修改原实验。
