# S2 三个首训块的服务器运行说明

在 Linux 服务器的 Bash 执行。把本次修改同步到服务器项目，保留原候选 CSV、P1-A/P1-B/P2 代码及 S1 科学审计目录。审计至少需要 S1 的 `recompute.py`、`metrics.csv`、`paths.csv` 和历史参照表。若要在路径对照表中包含 P1-A 精确逐日值，同步其 `scientific_audit/metrics.csv` 和 `paths.csv`。S2 使用独立运行目录和下载清单。已有 S2 时将 `RUN` 指向同一运行，保持配置一致。

## 1. 环境、空间和只读计划

```bash
PROJECT=/3261005002/projects/AI-GAMFS
CONDA_BASE=/3261005002/miniforge3
ENV_NAME=ai-gamfs
RAW=temp_asm
MODEL=model
CANDIDATES=data/p1b_candidate_dates.csv
RUN=results/P1B_multiseason_residual_dataset/s2_three_blocks
PROXY=                                      # 如有需要，填写现存代理 URL
P1B=score_research/experiments/P1B_multiseason_residual_dataset
AUDIT=docs/p1b_original/s2_audit.py
BLOCKS=(2024-12-02 2025-03-02 2025-06-02)
cd "$PROJECT" || exit 1
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
git rev-parse HEAD
df -h . "$RAW"
nvidia-smi
python -B "$AUDIT" plan --run "$RUN" --candidates "$CANDIDATES"
```

计划应列出每块 8 起报、64 主路径、4 附加路径、68 预测和 816 变量组合。三块合计 24、192、12、204、2,448。计划从正式 P1-B 划分和 `p1b_original.py` 的 S2 定义交叉核对，并检查每条路径的 UTC。此步骤不写文件。默认 `RAW=temp_asm` 与原 S1 溯源复算约定一致。若数据已放在其他位置，使用服务器名称含 `temp_asm` 的实际根目录，并在同一次运行始终传入同一位置。先用实际磁盘余量与已有产物估算新增空间，三块原始数据约 47 GB，若从空目录开始还需约 21 GB 预测、残差及前缀缓存。

## 2. 按块核验和补缺

```bash
MANIFEST="$RUN/download_verification"
mkdir -p "$RUN"
proxy_args=()
if [[ -n "$PROXY" ]]; then proxy_args=(--proxy "$PROXY"); fi
download_block() {
  local block="$1"
  python -Bu p1b_original.py --stage S2 --block "$block" --candidates "$CANDIDATES" \
    --data-dir "$RAW" --manifest-dir "$MANIFEST" --log-dir "$RUN/download_logs" \
    "${proxy_args[@]}" "${@:2}"
}
for block in "${BLOCKS[@]}"; do
  download_block "$block" --verify-only
done
```

查看 `download_verification/s2_<块首日>_files.csv`。每表 32 行，`verification_status=verified` 代表该文件通过。对仍有缺件或损坏的块执行：

```bash
# 改为实际需补齐的块，可逐块重复
download_block 2025-03-02 --download --workers 2 --resume
download_block 2025-03-02 --verify-only
```

下载器保留原有的本地核验、已验收文件复用和续传。其他块及 S1 不进入这次网络选择。S2 的原始累计状态仍可能显示 S1 待补，判断本次输入应看三个单块 CSV。

## 3. 正式输入检查、运行和失败续跑

```bash
BASE_ARGS=(--run "$RUN" --candidates "$CANDIDATES" --batch 48
           --geos-dir "$RAW" --reference-dir "$RAW" --model-dir "$MODEL")
DATE_LIST=$(python -B "$AUDIT" plan --run "$RUN" --candidates "$CANDIDATES" --format init) || exit 1
all_init=()
while IFS= read -r t; do all_init+=(--init "$t"); done <<< "$DATE_LIST"
python -Bu "$P1B/run_p1b.py" inspect "${BASE_ARGS[@]}" --inspect-selected "${all_init[@]}"
```

检查 `p1b_data_validation.json` 的 `initializations`，要求目标块八日起报全部为 `passed`。输入检查覆盖源字段、网格、解码时间和变量单位，平均窗口按原产品协议。新增的 `--inspect-selected` 会替换输入检查回执，补文件后重跑上述完整 24 日检查。

```bash
run_block() {
  local block="$1" dates t
  local -a init=()
  dates=$(python -B "$AUDIT" plan --run "$RUN" --candidates "$CANDIDATES" \
    --block "$block" --format init) || return
  while IFS= read -r t; do init+=(--init "$t"); done <<< "$dates"
  (
    set -o pipefail
    {
      python -Bu "$P1B/run_p1b.py" forecast "${BASE_ARGS[@]}" "${init[@]}" --hash-sources &&
      python -Bu "$P1B/run_p1b.py" build    "${BASE_ARGS[@]}" "${init[@]}" &&
      python -Bu "$P1B/run_p1b.py" analyze  "${BASE_ARGS[@]}" "${init[@]}"
    } 2>&1 | tee -a "$RUN/$block.log"
  )
}
for block in "${BLOCKS[@]}"; do
  run_block "$block" || printf 'Block failed: %s\n' "$block"
done
```

可以单独执行 `run_block 2025-03-02`。按 `per_init/<YYYYMMDD_HHMMSS>/status.json` 中 `forecast`、`build`、`analyze` 的 `state` 和 `error` 定位。根级 `status.json` 也保留全候选索引，只有 S2 清单中的 24 日计入本次完成。签名一致的完成分片会自动复用，阶段参数要与原运行一致。单日恢复示例：

```bash
t=2025-03-04T22:30:00Z      # 替换成失败日起报
# 如 forecast 已 complete，从 build 开始。如 build 也完成，从 analyze 开始。
python -Bu "$P1B/run_p1b.py" forecast "${BASE_ARGS[@]}" --init "$t" --hash-sources
python -Bu "$P1B/run_p1b.py" build    "${BASE_ARGS[@]}" --init "$t"
python -Bu "$P1B/run_p1b.py" analyze  "${BASE_ARGS[@]}" --init "$t"
```

## 4. 独立验收和结果定位

```bash
(
  set -o pipefail
  python -Bu "$AUDIT" audit --run "$RUN" --candidates "$CANDIDATES" \
    --transfer-manifest "$MANIFEST/p1b_file_manifest.csv" 2>&1 | tee -a "$RUN/audit.log"
)
```

- 三块全部完成以 `scientific_analysis/audit_status.json` 中 `state=passed` 和 `block_acceptance.csv` 为准。每块应有三阶段各 8、68 预测、816 组合以及读取器 8/8。审计目录的 `s2_record_plan.csv` 是计划，`records.csv` 是实际归档。
- `shard_failures.csv` 给出失败起报、分片目录和原因。统计未通过时检查 `agreement_keys.csv`、`agreement.csv` 与 `disagreements.csv`。指标比较数从实际对账计算。S1 的 246,120 仅用于历史测试。
- 科学结论及引用来自 `S2_scientific_audit.md`，逐值表为 `block_skill.csv`、`weak_cases.csv`、`aod12_daily_neighbors.csv`、`aod12_day_pairs.csv`、`tail.csv`、`tail_by_block.csv` 和 `path_order.csv`。验证集状态见 `p2_validation_readiness.csv`。本轮不执行 EOF。
- 输入大小、时轴及校验见 `p1b_data_manifest.csv` 和下载清单。逐起报 `metadata.json`、`model_calls.json` 与根级 `file_hashes.json` 保留模型、精度、GPU、代码指纹和路径执行信息。

