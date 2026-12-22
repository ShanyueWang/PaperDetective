# 规则覆盖与验收

脚本产出可核算的证据。Codex 负责确认图例、原话、材料版本、协议和替代解释。每个 ID 在 `coverage.json` 单独出现，细节可通过 `evidence_id` 回到相应证据文件。计算结果相同只代表在所列精度和范围内相符。

**执行入口**　表格由 `check_tables.py` 负责，曲线由 `extract_curves.py` 与 `check_curves.py` 负责，随机流由 `check_rng.py` 负责。媒体和文本分别用 `check_images.py`、`check_similarity.py`。记录检查由 `extract_pdf.py --audit` 调用共享模块 `_records.py`。所有页面来自 `extract_pdf.py`。每行给出实测函数或[语义场景](../tests/scenarios.md)。场景需按原片段验收，数值测试不能替代语义复核。

| ID | 最少输入 | 执行者 | 证据落点 | 无法核验的典型条件 | 正例与对照 |
|---|---|---|---|---|---|
| T1 | 打印值、口径、权重或图注 | 表格 + Codex | tables · 复算值、传播区间、最优候选 | 缺权重、SD 定义或比较组 | `test_sums_rounding`、`test_summary_and_bold`、`test_rounding_simulation` |
| T2 | 同篇具名行 | 表格 + Codex | tables · 对齐列、缺失列和有效数 | 常量行或有效列不足 | `test_aligned_transformations`、`test_ordinary_independent_tables` |
| T3 | 同表或原表两行 | 表格 | tables · 逐列差和偏移交集 | 不可比单位或设置 | `test_aligned_transformations`、`test_ordinary_independent_tables` |
| T4 | 至少四个有效点 | 表格 | tables · 斜率、截距、留出误差 | 训练数据退化或仅两点 | `test_aligned_transformations` |
| T5 | 逐列方向和对手 | 表格 + Codex | tables · 最优对手、并列、优势 | 指标方向未知 | `test_frontier_ties_and_lower` |
| T6 | 引用表与原表 | 表格 + Codex | tables · 恢复单列及全表的冠军 | 原始值、方向或协议未确定 | `test_restoration`、场景 A |
| T7 | 同条件重复值或正文声明 | 表格 + Codex | tables · 双方定位及冲突列 | 划分、预算、版本不对齐 | `test_claim_and_same_conditions` |
| F1 | 有序点及精度 | 随机流 + Codex | rng · 生成器、消费顺序、留出、对照 | 顺序未知或点太少 | `test_unknown_streams`、`test_offset_simulated` |
| F2 | 已标定轨迹或图形坐标 | 随机流 | rng · 趋势、平滑、衰减、对照图 | 信号低于提取误差 | `test_holdout_not_used_in_selection`、`test_paired_stream_is_conditional` |
| F3 | 成对轨迹及标签 | 曲线 + Codex | curve_checks · 区间、变换、误差、图 | 无有效变化或点不足 | `test_local_and_global`、`test_independent_curves_and_noisy_trends` |
| F4 | 共同采样点、种子说明 | 曲线 + Codex | curve_checks · 二阶差、时滞与配对来源 | 残差或共同样本不足 | `test_shared_noise` |
| F5 | 逐次曲线、粗线、含义 | 曲线 + Codex | curve_checks · 最大偏差、位置、误差界 | 图例不明只能条件性陈述 | `test_summaries`、场景 B |
| F6 | 逐次数据、双界、样本数和定义 | 曲线 | curve_checks · SD、SEM 或 CI 复算 | 缺 n、ddof 或分布 | `test_summaries` |
| F7 | 二维坐标对及绘制顺序 | 曲线 + 随机流 | curve_checks、rng · 匹配点对、遮挡和坐标流 | 丢失配对或大量遮挡 | `test_scatter_occlusion`、场景 B |
| F8 | 可比原始流、图片或视频 | 媒体 + Codex | images · 字节、像素、感知与局部结果 | 原始字节不可得时禁称字节相同 | `test_pdf_streams_and_attachment`、`test_reencoding_local_and_lookalikes`、`test_video_bytes` |
| F9 | 数值声明、对应曲线 | 曲线 + Codex | curve_checks · 末值、极值、趋势、点数和排名 | 检查点或评测集不一致 | `test_end_claims_and_grid` |
| C1 | 两篇结果行与来源注释 | 表格 + Codex | tables、review · 双方角色与来源 | 缺对照或原始归属 | `test_roles_and_ablation`、场景 C |
| C2 | 两篇图或媒体 | 曲线 + 媒体 + Codex | curve_checks、images、review · 位置与披露 | 缺对照、同一作品版本 | `test_local_and_global`、场景 B |
| C3 | 方法定义、检查点、匹配行 | 表格 + Codex | tables、review · 改名与设置对齐 | 缺方法映射 | `test_roles_and_ablation`、场景 C |
| C4 | 消融变体、模块及归因 | 表格 + Codex | tables、review · 组件、对照和变化 | 仅名称相似 | `test_roles_and_ablation`、场景 C |
| C5 | 至少两份正文 | 文本 + Codex | similarity · 双侧页内位置、覆盖率与余弦 | 过滤后文本不足 | `test_two_similarity_methods`、`test_template_quotes_bibliography_and_common_definition` |
| C6 | 双向引用、版本、时间及实质重合 | 记录 + Codex | records、review · 两个方向和时间线 | 未检别名或投稿时间未知 | `test_citations`、场景 D |
| E1 | N、G、二元等权及原字符串 | 表格 + Codex | tables · 可行整数或邻近分数 | 宏平均、Pass@K、部分得分 | `test_protocol` |
| E2 | 官方任务清单和论文子集 | 记录 + Codex 联网 | records、review · 版本、过滤及分母 | 无官方记录或子集未确认 | `test_official_and_conditions`、场景 E |
| E3 | 声明及对应运行 | 记录 + Codex | records · 运行、种子和样本计数 | 缺运行映射或统计单位 | `test_omitted_and_best_and_failure`、场景 E |
| E4 | 可检验原话及支撑证据 | 表格 + Codex | tables、review · 反例与独立支持 | 表述范围不明 | `test_claim_and_same_conditions`、`test_scoped_task_ranks`、场景 F |
| E5 | 同数据集划分 ID 或选择记录 | 记录 + Codex | records · 交集摘要和反馈路径 | 无可靠 ID、选型证据 | `test_split_intersection`、`test_split_versions_remain_distinct`、`test_versioned_logs_and_incomplete_feedback`、场景 G |
| E6 | 各方法运行配置 | 记录 + Codex | records · 逐项设置差异 | 缺版本、预算或评分器 | `test_official_and_conditions`、场景 G |
| D1 | 代码、执行来源及实测声称 | 静态数据流 + Codex | records · 随机源到输出的路径与分支 | 无法确认分支执行 | `test_data_flow`、场景 H |
| D2 | 字面量、绘图调用和日志 | 静态数据流 + Codex | records · 数值及可追溯记录 | 手工值缺来源 | `test_manual_and_filtered`、场景 H |
| D3 | 记录、报告值与聚合规则 | 记录 + Codex | records · 复算、误差及样本位置 | 日志不全或失败计分未知 | `test_omitted_and_best_and_failure`、`test_source_records_to_pdf`、`test_long_logs_and_source_lines`、`test_trajectory_reproduction_and_disclosed_transforms` |
| D4 | 变换前后或入选清单 | 记录 + Codex | records · 处理步骤及处理前后结果 | 仅可见静态分支 | `test_manual_and_filtered`、`test_omitted_and_best_and_failure`、`test_source_records_to_pdf`、`test_long_logs_and_source_lines`、`test_trajectory_reproduction_and_disclosed_transforms` |
| D5 | 可见运行与报告子集 | 记录 + Codex | records · 漏报、失败及 best-of-N | 缺全体记录或筛选规则 | `test_omitted_and_best_and_failure`、场景 H |

故障验收见 `test_network_and_corrupt`、`test_urls_and_challenge`、`test_bitmap_and_missing_ocr`、`test_geometry_only_scope_and_existing_files`。完整数字复算和可移植命令由 `test_report_and_replay` 检查。
