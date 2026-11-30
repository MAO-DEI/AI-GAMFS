# 运行 P1-B 多季节数据构建

见 [实验协议](protocol.md)。从服务器仓库根目录执行。先同步两个新实验目录、P1-A 依赖和候选 CSV。候选清单来自 P1-A 科学审查，默认位置为原结果目录，也可以通过 `--candidates` 指定。大文件按检查清单逐块准备。

```bash
cd /3261005002/projects/AI-GAMFS
source /3261005002/miniforge3/etc/profile.d/conda.sh
conda activate ai-gamfs
P1B=score_research/experiments/P1B_multiseason_residual_dataset
DATASET=results/P1B_multiseason_residual_dataset/p1b_calendar_v1
CANDIDATES=results/P1A_multi_init_residual_characterization/scientific_audit/p1b_candidate_dates.csv
nvidia-smi
free -h
df -h .
python -B "$P1B/run_p1b.py" inspect --run "$DATASET" --candidates "$CANDIDATES"
```

`--geos-dir`、`--reference-dir`、`--model-dir` 可指定不同数据位置，默认 `temp_asm`、`temp_asm`、`model`。若覆盖这些路径，在同一运行的每个阶段传入相同参数。候选清单与配置保存在运行目录。数据检查输出全部 768 个预期文件、实际文件路径和下载地址。检查状态为 missing 的文件需按季节整块准备。URL 根据仓库现有 NASA 归档规则生成，远端逐文件状态待检查。

```bash
# 单日起报冒烟，需该日四个产品已通过 inspect。
python -B "$P1B/run_p1b.py" forecast --run "$DATASET" --batch 48 --init 2024-09-02T22:30:00Z
python -B "$P1B/run_p1b.py" build --run "$DATASET" --batch 48 --init 2024-09-02T22:30:00Z
# 首批资料就绪后，逐级扩大批次。
python -B "$P1B/run_p1b.py" all --run "$DATASET" --batch 48
python -B "$P1B/run_p1b.py" all --run "$DATASET" --batch 96
nohup python -B "$P1B/run_p1b.py" all --run "$DATASET" --batch 192 > p1b.nohup.log 2>&1 &
tail -f p1b.nohup.log
```

可独立重跑 `inspect`、`forecast`、`build`、`analyze`、`aggregate`、`report`。同一运行自动恢复已验收日期。补齐数据后重跑 `inspect`，再用 `--init` 重试失败日期。`--hash-sources` 记录大文件内容身份，采用该选项的运行应一致传入。`--refresh-forecast` 重算指定日期前缀。服务器进程异常退出留下 `.running` 时，确认对应进程已退出后再清理孤留锁。`--include-test-diagnostics` 仅在 P2 冻结并完成留出后用于 `analyze` 和 `aggregate`。

`p1b_split_manifest.csv`、`p1b_split_audit.json` 和日分片状态用于追溯样本及划分。 `catalog.Dataset.sample` 支持按起报、变量、时效和路径加载四个物理对象和掩码，`select` 按集合选择日期。 `forecast_condition` 返回原始 54 通道预报。持续性残差从同一起报初值与参考重算。 `statistics` 与 `report.html` 输出季节诊断。

P1-A 科学审查记录每起报原始产品约 1.96 GB。192 个起报约 377 GB，另有共享权重约 19.4 GB。八个主时效的预测分片估算约 55 GB，气溶胶分片约 35–43 GB，前缀缓存约 70 GB。P1-A RTX 4090 D 单日全路径约 41–62 秒，192 天约 2.2–3.3 小时是含同样路径开销的量级参照。新服务器先用单日的状态和资源监视核对耗时、峰值及磁盘吞吐。正式构建按日期写盘，磁盘不足时优先分批准备和归档来源文件。

从接收端复制结果，保留目录结构。仅阅读统计时可只同步清单、统计与报告。需要复算时一并同步 `per_init`。

```bash
rsync -av "$GAMFS_SERVER:/3261005002/projects/AI-GAMFS/$DATASET/" "$DATASET/"
```
