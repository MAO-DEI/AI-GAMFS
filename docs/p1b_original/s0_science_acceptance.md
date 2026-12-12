# P1-B S0 单起报验收与 S1 执行命令

S0 使用原清单中的 SON 训练块首日，起报为 2024-09-02 22:30 UTC。验收脚本在
新目录中运行，复用正式 P1-B 的配置、原 P1-A 的 inspect/forecast/build，以及
P1-B/P2 共用的 Dataset 读取接口。S0 不纳入天气块聚合和 P2 拟合。

## S0 服务器验收

将 accept_s0.py 同步到服务器同一相对路径。在项目目录执行：

~~~bash
cd /3261005002/projects/AI-GAMFS
source /3261005002/miniforge3/etc/profile.d/conda.sh
conda activate ai-gamfs

P1B=score_research/experiments/P1B_multiseason_residual_dataset
CANDIDATES=data/p1b_candidate_dates.csv
S0_RUN=results/P1B_multiseason_residual_dataset/s0_science_acceptance

python -Bu "$P1B/accept_s0.py" --run "$S0_RUN" --candidates "$CANDIDATES"
cat "$S0_RUN/s0_acceptance.md"
~~~

S0_RUN 必须是新目录。脚本先读取原下载清单状态，在新目录中调用下载程序的
verify-only 重新校验文件和 SHA-256。已有 SHA-256 时核对哈希一致。启用了自定义
下载目录或清单目录时，分别传入 --data-dir 和 --download-manifest。可传
--model-dir 与 --device 指定权重目录和 CUDA 设备。S0 验收无需访问 NASA。

预处理和参考场输入检查先于 CUDA 检查执行。若报告中的 cuda_probe 表示 CUDA
不可用，在实际运行验收的同一个容器及 Conda 环境下，检查 GPU 和 PyTorch：

~~~bash
nvidia-smi -L
python -c 'import os,sys,torch; print("python:",sys.executable); print("torch:",torch.__version__); print("compiled CUDA:",torch.version.cuda); print("available:",torch.cuda.is_available()); print("device count:",torch.cuda.device_count()); print("CUDA_VISIBLE_DEVICES:",repr(os.getenv("CUDA_VISIBLE_DEVICES")))'
~~~

compiled CUDA 为 None 表示当前 Python 环境的 PyTorch 未包含 CUDA 支持。如果
包含 CUDA 但容器查不到 GPU，先检查 GPU 分配和透传。修复后使用新的 S0_RUN
目录重新执行验收，保留旧报告。

验收覆盖完整 54 通道及单位、FP16 初始往返和 FP32 递推所用的原配置、八条
主路径及四条去重后的附加路径、八个 MERRA-2 有效时刻及参考文件来源。原配对流程
负责网格和物理单位对齐。验收逐路径复核输出、12 个气溶胶变量、有效掩膜和
reference - forecast 数值恒等式，并通过 P2 使用的接口读取 12 h AOD 与
54 通道条件预测。验收 JSON 记录每条路径的缺测数、数值范围、源和模型 SHA-256、
推理与构建阶段耗时、PyTorch 峰值 allocated/reserved，以及原始文件和逐起报
衍生文件的字节数和文件系统分配量。PyTorch 显存峰值只涵盖本进程的 PyTorch 分配。
forecast 阶段时间包含权重加载、指纹检查、推理和输出写入。逐起报衍生占用包含缓存。

## S1 下载

只有 S0 报告中 eligible_for_s1 为 true 时，才手动启动 S1。示例为 Linux 服务器
的现有 Mihomo 代理方式。若 NASA 可直接访问，可省略 --proxy。先确认没有其他任务
持有同一数据及清单目录的锁。

~~~bash
python -c 'import json,sys; d=json.load(open(sys.argv[1], encoding="utf-8")); sys.exit(0 if d["eligible_for_s1"] else "S0 未通过")' \
  "$S0_RUN/s0_acceptance.json" &&
mkdir -p logs/p1b_original &&
(
  nohup python -u p1b_original.py --stage S1 --candidates "$CANDIDATES" \
    --proxy http://127.0.0.1:17890 --download --workers 2 --resume \
    >> logs/p1b_original/S1.log 2>&1 < /dev/null &
  echo "$!" > logs/p1b_original/S1.pid
)
tail -n 30 logs/p1b_original/S1.log
~~~

## S1 完整天气块推理与残差分析

等 S1 下载退出后执行。明确选择原块的八个日期，先检查 S1 文件 READY，
再用正式 P1-B inspect 核对该八日块在 runnable_blocks 中。通过两项检查后，
依次运行 forecast、build、analyze。首日保留原协议的接力对比，其余七天按
原协议执行八条主路径。输出限定为逐日起报残差诊断。

~~~bash
S1_RUN=results/P1B_multiseason_residual_dataset/s1_son_block
init=()
for day in {02..09}; do
  init+=(--init "2024-09-${day}T22:30:00Z")
done
common=(--run "$S1_RUN" --batch 48 --candidates "$CANDIDATES" "${init[@]}")

if python -B p1b_original.py --stage S1 --candidates "$CANDIDATES" --verify-only &&
   python -Bu "$P1B/run_p1b.py" inspect "${common[@]}" &&
   python -c 'import json,sys; d=json.load(open(sys.argv[1], encoding="utf-8")); sys.exit(0 if "2024-09-02" in d["runnable_blocks"] else "S1 八日天气块未通过科学输入检查")' \
     "$S1_RUN/p1b_data_validation.json"
then
  python -Bu "$P1B/run_p1b.py" forecast "${common[@]}" --hash-sources &&
  python -Bu "$P1B/run_p1b.py" build "${common[@]}" &&
  python -Bu "$P1B/run_p1b.py" analyze "${common[@]}"
fi
~~~
