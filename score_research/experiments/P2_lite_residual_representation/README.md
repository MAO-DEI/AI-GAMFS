# P2-lite · S1 AOD 12 h 残差表示

论文第 2.2 节提出固定预报族残差的低维结构，第 3.1 节将残差表示为历史中心与训练期基底的组合。P2-lite 使用 S1 的 AOD 12 h 直达物理场检验该表示，比较参考 R、持续性残差 R−I 和骨干残差 R−F。只评价一个历史块。Oracle 使用当日真实目标计算系数，衡量表示上限。正式 P2 的划分、门槛、留出以及历史产物按原协议管理。

## 服务器一次运行

同步本目录。同目录的 p2_lite_numerics.py 随实验部署，包含从正式 P2 镜像的 EOF 与指标实现。服务器仍需现有 P1-B 的 catalog.py 及其依赖的 P1-A/P0 模块。沿用 ai-gamfs 环境中的 NumPy、SciPy、Pandas、PyYAML、xarray、NetCDF4 和 Matplotlib。采用 CPU 上八样本的面积加权 Gram 分解。

~~~bash
cd /3261005002/projects/AI-GAMFS || exit 1
source /3261005002/miniforge3/etc/profile.d/conda.sh
conda activate ai-gamfs
P2L=score_research/experiments/P2_lite_residual_representation
S1=results/P1B_multiseason_residual_dataset/s1_son_block
OUT=results/P2_lite_residual_representation/s1_aod12
python -Bu "$P2L/run_p2_lite.py" all --s1 "$S1" --out "$OUT"
~~~

保留 S1 根目录的 p1b_split_manifest.csv 以及 20240902_223000 至 20240909_223000 的每个 per_init 分片。每个分片需要 status.json、data/forecasts.nc、residuals.nc，以及状态所引用的 forecast 阶段小型产物，通常为 metadata.json 和 model_calls.json。原始 GEOS-FP/MERRA-2 文件、权重和推理前缀缓存不参与本轮。S1 的相同日期在 S0 中另有归档，使用这里指定的 S1 目录。

新计算创建新的 OUT，已有输出应指定另一个目录。若计算已完成而绘图或汇总中断，通过下列命令读取同一目录继续。无需再读 S1。

~~~bash
python -B "$P2L/plot.py" --out "$OUT"
python -B "$P2L/summarize.py" --out "$OUT"
~~~

## 设计和口径

- 八日描述性分解逐目标保存谱、各模态和累计方差贡献、数值秩及全部共同可用秩的样本内误差。时间评价固定 9 月 6–9 日，每天用此前所有日期拟合，另用固定前四日拟合分别评价同样的后四日。时间比较秩为 0、1、2。
- 各目标使用同一批次历史训练交集与评价有效掩码。固定和扩展窗在每个评价日用相同的评分空间。权重为 cos(latitude)，零权重极点不参加拟合或评分。减去该目标训练均值后，按权重平方根做 EOF。r=0 是训练均值。检查时间顺序、文件坐标、权重、合法秩、正交性及固定日期同掩码下逐秩 RMSE 非增。
- 空间粗化按 2×4、4×8、8×16 个全球等经纬度箱划分。对真实评价目标减去扩展窗训练均值，求每箱面积加权平均，再通过周期经度的双线性插值恢复网格并加回训练均值。南北边界延拓最近箱中心。每场需要 8、32、128 个系数，作为空间表示预算对照。
- 目标 RMSE 同时保留物理重构 RMSE、原始骨干 RMSE、RRMSE 和相对训练均值 SSE 改善率。正负残差保持原值。SSE 用未归一化余弦面积权重，RMSE 用权重和归一化。
- Top 0.1%、1%、5% 按共同有效正面积格点的绝对真值排序，取 ceil(p×格点数)，并列按固定展平顺序。各目标的自有热点另列。三者还原到物理场后，以还原场减骨干 F 得到隐含订正，统一与真实骨干残差 R−F 比较。重构热点独立排序。IoU、召回和符号正确率均按面积计算。峰值报全场绝对最大值保留率与真实峰值位置保留率。幅度分位偏差用全场有效格点的普通绝对幅度分位数。

## 下载哪些结果

先取 summary.md、所有 CSV、metadata.json、config_snapshot.yaml、experiment_complete.json 和 figures/。需要独立重绘图时再取 inputs.npz、models/ 中的 descriptive_08_residual.npz 和 reconstructions/。需要恢复任意拟合和重建潜在系数时保留整个 models/、latent_coefficients.csv 及 inputs.npz；样本内重构可用对应基底、均值和系数重放。模型 NPZ 使用现有 EOF 保存格式。reconstructions/ 中保存四个评价日三目标重构场。加回 inputs.npz 中对应的初值或骨干，即可得到还原状态。

指标表保留样本内、固定和扩展三种拆分。method_summary.csv 按日期等权汇总。图件为英文、400 dpi PNG 与 PDF，可从归档数值反复生成。
