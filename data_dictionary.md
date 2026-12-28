# 数据字典与输出索引

原始来源为 [Audience Expansion Dataset · 阿里云天池 50893](https://tianchi.aliyun.com/dataset/50893)。按平台要求获取数据，文件名或样本规模可能随版本变化。不要将原始数据或凭据提交到版本库。三表均为逗号分隔、无首行列名。运行后对照 output/audit.json 中的 SHA-256 和行数。与本版不同的数据不保证复现相同结果。

| 文件 | 列（依次） | 数据粒度及约定 |
|---|---|---|
| effect_tb.csv | dt, user_id, label, dmp_id | dt 是取值 1/2 的切片编号。user_id 是匿名编号。label 为 0/1 是否点击。dmp_id 为 1/2/3 组号。三列 dt、user_id、dmp_id 唯一。 |
| seed_cand_tb.csv | dt, user_id, role | 首列暂作对齐键，role 为 seed 或 cand。相同键同时拥有两标签时归为 both，关联只用于审计。 |
| emb_tb_2.csv | user_id, vec | 第二列是带引号的逗号分隔向量。仅检查分量数、有限值与匹配率，不推断维度含义。 |

## 结果表

- audit.json：原始版本、行数、独立用户数、跨组及双标签诊断。matched_vector_id_extremes 统计匹配且编号小于 200000 或大于 5800000 的人数，仅用于检查覆盖分布。
- memberships、composition：每人归属的组数、各组跨组人数占比、剔除的点击人数比例及点击占比变化。
- segments、first_record、sql_check：组内人数 users、点击人数 clicked、占比 rate。scope 为 all（全量）、single（仅单组）、multi（跨组）。first_record 用首次记录作反例。sql_check 仅在 --sql 时生成。
- comparisons：左组减右组。shared 为两组交集，gap_pp 为占比差，relative_pct 为相对差异的百分数，se_pp 为用户聚类标准误。z_cluster 为双侧 Wald 检验的统计量。log10_p 为 P 值的常用对数，log10_p_bonf 为每一口径内三次比较校正后的对数。low95/high95 为单项区间，bonf_low/high 为同时区间。仅单组样本另给 z_pooled 与 log10_p_pooled，其他口径对应单元格留空。
- periods、periods_single、balanced_periods：当期全量、仅单组和两切片等权结果。gap_changes 是切片 2 减切片 1 的差值变化及逐项区间，不作因果解读。period_mix 以全期跨组状态分层，weight 为层在本组本切片的权重。
- mix_decomposition：mix_pp = 各层平均比例乘相应权重差后求和。within_pp = 各层平均权重乘相应比例差后求和。相加等于实际差异。使用两组算术平均。
- roles_raw、roles、join_impact、cand_only：原始标签行数、关联状态、按记录模拟直接关联导致的重复计数、仅 cand 记录按用户重算。base 为原始日志，naive 为未消除双标签时的模拟关联。
- embedding_coverage：has_vector 表示用户是否可匹配向量。planning_example 为未来实验的假设参数，不代表实际已经达到样本量。基准率 baseline、最小差异 mde 为比例，n_per_arm 为每组人数。
- 所有后缀 _pp 用百分点，_pct 用百分数，rate、share、weight 用 0 至 1 比例。各切片中同一用户每组只有一行。

## 共有用户配对表

paired_users.csv 每行只比较一对组别。shared 是两组交集人数。only_left 和 only_right 分别为只在左组或只在右组点击的人数，both_clicked 和 neither_clicked 分别是两组都点击和两组都未点击的人数。四项相加等于 shared。gap_pp = 100 × (only_left − only_right) ÷ shared。进入第三组的用户仍可纳入配对。

## 检验与合成实验

- mcnemar.csv 用真实配对汇总表计算。chi2_cc 为连续性校正后的 McNemar 卡方值，p 为双侧检验的渐近概率，p_bonf 为三项配对检验单独校正的值。
- sim_srm.csv 对模拟分流人数 n_a、n_b 检查 1∶1 比例。planned 为正常分流，drop_5pct_B 为人为扣减 B 组记数。chi2 为卡方值，stop 表示 p < 0.001 时暂停。
- sim_effects.csv 中情景 AA 和 AB 共用一份合成用户分组，激活事件分别生成。seed 指根随机种子，assumed_diff_pp 为预设激活概率差。events_a、events_b 是激活人数，rate_a、rate_b 为比例，diff_pp、relative_pct 表示 B 相对 A 的百分点差、相对百分数。z 和 p 指双侧合并比例检验，low_pp、high_pp 是非合并 Wald 区间的端点。
- sim_plan.csv 中 baseline、mde 是小数比例，n_per_arm 为每组计划样本量，min_enroll_days 按每日共 1 万人且至少覆盖 7 天估算。sim_power.csv 每行对应一个固定的每组人数和设定差异 delta_pp。repeats 是模拟次数，rejection_rate 和 mc_se 是拒绝率及其蒙特卡洛标准误，单位为比例。
- sim_ 开头的四张表全部来自合成数据，与历史用户没有关联。这里的 5% 只是计算假设。
