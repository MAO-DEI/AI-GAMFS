# Linux 容器 Mihomo 使用手册

本文使用服务器上已确认的 Mihomo 路径。所有命令都在与 P1-B 下载程序相同的 Linux 容器中执行。

| 项目 | 路径或值 |
|---|---|
| 可执行文件 | `/3261005002/.local/bin/mihomo` |
| 配置目录 | `/3261005002/.config/mihomo` |
| 配置文件 | `/3261005002/.config/mihomo/config.yaml` |
| HTTP/SOCKS 混合监听 | `127.0.0.1:17890` |
| 日志 | `/3261005002/.config/mihomo/mihomo.log` |
| PID 文件 | `/3261005002/.config/mihomo/mihomo.pid` |

## 初始化变量

每次新开终端，可以先执行这三行，后面的命令均使用这些变量。

~~~bash
MIHOMO_BIN=/3261005002/.local/bin/mihomo
MIHOMO_DIR=/3261005002/.config/mihomo
MIHOMO_PROXY=http://127.0.0.1:17890
~~~

## 查看状态

~~~bash
pgrep -ax mihomo
curl -q --noproxy '*' -sS -o /dev/null --max-time 3 \
  -w 'HTTP %{http_code}\n' http://127.0.0.1:17890/
~~~

用 `pgrep` 确认 Mihomo 进程，用日志中的监听行确认它绑定的端口。直接访问监听端口
只用于检查本地 HTTP 响应，确认代理可用还需运行后面的 NASA 测试。如果 `curl`
立即报 `Connection refused`，该端口当前没有监听。用 `"$MIHOMO_BIN" -v` 查看版本。

## 启动

先查状态，确认没有运行中的 Mihomo，再执行：

~~~bash
if "$MIHOMO_BIN" -t -d "$MIHOMO_DIR" -f "$MIHOMO_DIR/config.yaml"; then
  touch "$MIHOMO_DIR/mihomo.log"
  nohup "$MIHOMO_BIN" -d "$MIHOMO_DIR" -f "$MIHOMO_DIR/config.yaml" \
    >> "$MIHOMO_DIR/mihomo.log" 2>&1 < /dev/null &
  echo "$!" > "$MIHOMO_DIR/mihomo.pid"
fi
~~~

配置测试通过后，`nohup` 将 Mihomo 留在后台。看到
`Mixed(http+socks) proxy listening at: 127.0.0.1:17890` 表示代理端口已就绪。
退出终端后，Mihomo 会随容器继续运行。若平台停止或回收容器，重新进入后需再次启动。

## 查看日志

~~~bash
tail -n 30 "$MIHOMO_DIR/mihomo.log"
tail -F "$MIHOMO_DIR/mihomo.log"
~~~

按 `Ctrl+C` 可以退出实时日志查看，后台代理继续运行。

## 停止与重启

先确认 PID 对应的是本文启动的 Mihomo：

~~~bash
MIHOMO_PID=$(cat "$MIHOMO_DIR/mihomo.pid")
ps -p "$MIHOMO_PID" -o pid,stat,args
~~~

如果显示的确是 `/3261005002/.local/bin/mihomo`，再执行：

~~~bash
kill -TERM "$MIHOMO_PID"
pgrep -ax mihomo
~~~

若 `ps` 只有表头，或 `kill` 提示 `No such process`，说明记录的进程已不存在。
PID 文件缺失或过期时，用 `pgrep -ax mihomo` 查看是否还有 Mihomo 实例。
重启时等旧进程退出且端口释放，再执行“启动”一节。走该代理的下载会受停机影响，
可以在 Mihomo 恢复后用原下载命令带 `--resume` 恢复。

## 测试代理能否访问 NASA

以下命令只请求响应头，不读取 Earthdata 凭据或下载文件正文。`HTTP CONNECT`
是代理建立隧道的状态，`HTTP` 是目标站点的响应状态。

~~~bash
for url in \
  'https://urs.earthdata.nasa.gov/' \
  'https://goldsmr4.gesdisc.eosdis.nasa.gov/data/MERRA2/M2T1NXAER.5.12.4/2024/09/MERRA2_400.tavg1_2d_aer_Nx.20240903.nc4'
do
  curl -q --noproxy '' --proxy "$MIHOMO_PROXY" \
    -sS -I -o /dev/null --connect-timeout 10 --max-time 20 \
    -w 'HTTP CONNECT %{http_connect}, HTTP %{http_code}  %{url_effective}\n' "$url"
done
~~~

- 目标站点返回 HTTP 状态码，说明该次测试收到服务端响应。认证和文件校验仍以 P1-B 实际结果为准。
- `Connection refused` 时，先检查端口是否监听。当前容器使用 `17890`。
- `HTTP 000` 配合超时或 TLS 错误，查看下面的路由日志。如果目标域名走了 `DIRECT`，
  检查规则是否选中了预期线路。如果已走代理，检查该节点是否能连接相应站点。

~~~bash
grep -E 'urs\.earthdata\.nasa\.gov|goldsmr4\.gesdisc\.eosdis\.nasa\.gov|portal\.nccs\.nasa\.gov' \
  "$MIHOMO_DIR/mihomo.log" | tail -n 20
~~~

## 让正式 P1-B 下载使用代理

需要服务器上的 `p1b_original.py` 和 `p1b_transfer.py` 已更新到支持 `--proxy`
的版本。脚本默认直连。把 `--proxy` 写入实际启动命令。已在运行的直连进程会继续
使用它启动时的参数，请等它退出后再启动另一个相同的 S0。

~~~bash
cd /3261005002/projects/AI-GAMFS
source /3261005002/miniforge3/etc/profile.d/conda.sh
conda activate ai-gamfs

python -u p1b_original.py --stage S0 \
  --candidates data/p1b_candidate_dates.csv \
  --proxy "$MIHOMO_PROXY" --check-remote
~~~

远程检查通过后，下载可以放到后台：

~~~bash
mkdir -p logs/p1b_original
nohup python -u p1b_original.py --stage S0 \
  --candidates data/p1b_candidate_dates.csv \
  --proxy "$MIHOMO_PROXY" --download --workers 1 --resume \
  >> logs/p1b_original/S0.log 2>&1 < /dev/null &
echo "$!" > logs/p1b_original/S0.pid
tail -F logs/p1b_original/S0.log
~~~

从 `[DOWNLOAD]` 行查看当前文件和进度。需要确认实际用了哪条线路时，核对 P1-B
进程的参数和 Mihomo 日志。日志中的 `using DIRECT` 表示请求经过 Mihomo 后仍走直连。

~~~bash
ps -ww -p "$(cat logs/p1b_original/S0.pid)" -o args=
~~~

下载进程退出后检查 S0 是否达到 READY。此步骤只检查本地文件。

~~~bash
python p1b_original.py --stage S0 \
  --candidates data/p1b_candidate_dates.csv --verify-only
~~~

## 参考

- [Mihomo 官方启动文档](https://wiki.metacubex.one/en/startup/)
- [Mihomo 官方代理端口文档](https://wiki.metacubex.one/en/config/inbound/port/)
- [正式 P1-B 下载说明](README.md)
