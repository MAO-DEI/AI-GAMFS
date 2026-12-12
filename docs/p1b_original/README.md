# 原 P1-B 天气块下载

正式数据使用根目录的 p1b_original.py。它直接读取原始 p1b_candidate_dates.csv，
使用 CSV 中的起报、季节、划分和块起始日期。p1b.py 是此前独立的稀疏采样入口。
原阶段清单默认写入 results/P1B_multiseason_residual_dataset/staged_download/。
默认读取随代码分发的 data/p1b_candidate_dates.csv。该文件是原始审计 CSV 的逐字节
副本。已有服务器脚本若仍从 results/ 寻找清单，可传入
`--candidates data/p1b_candidate_dates.csv`。持续建设时使用相同的数据目录和清单目录。
程序记录候选 CSV 的 SHA-256，防止在既有目录中更换候选表。

## Linux 环境和首个起报

在 Earthdata Login 授权 NASA GES DISC。将 Earthdata 登录账户配置到
~/.netrc 中 urs.earthdata.nasa.gov 对应的 machine 条目。程序在内存中保存会话
cookie。确认 Python 环境能导入 requests、numpy 和 netCDF4。

~~~bash
cd /3261005002/projects/AI-GAMFS
source /3261005002/miniforge3/etc/profile.d/conda.sh
conda activate ai-gamfs
chmod 600 ~/.netrc
python -c 'import requests, numpy, netCDF4'

python p1b_original.py --stage S0 --dry-run
python p1b_original.py --stage S0 --check-remote
python -u p1b_original.py --stage S0 --download --workers 1 --resume
python p1b_original.py --stage S0 --verify-only
~~~

如果已有的 ai-gamfs 环境只缺 requests，激活环境后运行
`python -m pip install requests`，然后重新执行 S0 远程检查。

如果容器通过本地 Mihomo 的 HTTP 或 mixed 端口访问 NASA，在
`--check-remote` 和 `--download` 命令上都添加
`--proxy http://127.0.0.1:17890`，按实际监听端口替换。未传入该参数时直接连接。

S0 是 2024-09-02 22:30 UTC。确认单起报 READY 后，S1 将补齐 2024-09-02
至 2024-09-09 的训练块。各阶段均为累计建设。默认数据目录为项目的 temp_asm。
指定 --data-dir、--manifest-dir 或 --candidates 时，在后续命令中保持相同参数。
--limit 只限制本次校验或传输，阶段验收依然按完整阶段计算。

## 逐步建设和后台运行

~~~bash
mkdir -p logs/p1b_original
nohup python -u p1b_original.py --stage S1 --download --resume   > logs/p1b_original/S1.log 2>&1 &
echo $! > logs/p1b_original/S1.pid
tail -f logs/p1b_original/S1.log
~~~

日志用 HEAD 和 GET 显示正在检查或等待响应的文件。传输期间每约 5 秒有新数据时
写入一行进度，包含文件名、百分比、累计 MiB 和本次传输平均速度。续传从已保留的
字节位置开始显示。VERIFY 表示正在校验，SAVED 表示校验通过并已保存为正式文件。

每次选定一个后续阶段，等待上一阶段退出后再启动。

~~~bash
stage=S2  # 后续依次选择 S3、S4、S5、S6
nohup python -u p1b_original.py --stage "$stage" --download --resume   > "logs/p1b_original/$stage.log" 2>&1 &
echo $! > "logs/p1b_original/$stage.pid"
tail -f "logs/p1b_original/$stage.log"
~~~

S7 仅在明确开展独立测试时运行，远程探测也要求 --allow-test。

~~~bash
python -u p1b_original.py --stage S7 --download --allow-test --resume
~~~

需要中断时，先核对进程身份，再发送 TERM。恢复时用相同阶段及目录重跑原命令，
保留 --resume。服务器提供匹配的强 ETag 且确认字节范围时继续下载部分文件。

~~~bash
stage=S2
ps -fp "$(cat "logs/p1b_original/$stage.pid")"
kill -TERM "$(cat "logs/p1b_original/$stage.pid")"
# 恢复并完成后做独立验证
python p1b_original.py --stage "$stage" --verify-only
~~~

## 清单和验收

- original_192_candidates.csv 保存所有 192 个原始起报及首次所需阶段。
- p1b_sample_file_mapping.csv 保存每起报的三份 GEOS-FP 文件和八个有效时刻的
  MERRA-2 文件及时间索引。p1b_file_manifest.csv 保存所有唯一文件及校验结果。
- current_stage_samples.csv 和 current_stage_files.csv 给出当前完整阶段范围。
  staged_download_plan.csv 列出各阶段的计划新增量、累计量、当前剩余量和目标盘
  可用空间。文件大小优先用 HEAD 返回的 Content-Length，缺省采用 P1-A 同类均值。
- p1b_download_status.csv 记录逐起报状态。S0 READY 验收单起报链路。
  weather_block_status.csv 只有在完整八日起报均 READY 时才标记块 READY。
  staged_download_plan.csv 另记阶段数据状态和全 192 起报的数据状态。
  正式科学验收字段始终为 not_evaluated，正式 P1-B 和 P2 仍各自执行原有验收。
- download_benchmark.csv 记录实际完成的 HTTP 传输。默认错误日志位于
  logs/p1b_original/p1b_errors.log。HTTP 404/410 记录在文件结果中，原日期保留。
  401/403 或 HTML 响应时检查 Earthdata 授权。容量不足时应换用有足够空间的数据盘。
  下载前会先核对已有文件和待传文件的远程元数据，无法访问的文件保留错误状态。

## P2 后续配置事项

固定变量、固定时效、固定路径分别拟合 EOF 时，训练样本中心化后各行之和为零，
所以理论秩上限为 min(N_train - 1, 空间维数)。原 128 个训练起报至多支持
127 个非零模态。实际数值秩可能更低。P2 后续配置需要据此修订和验收。
