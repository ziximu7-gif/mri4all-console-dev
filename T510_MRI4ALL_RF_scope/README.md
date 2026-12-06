# T510 裸板与 MRI4ALL 联调

J24 可以留空。电脑通过以太网把 MaRGA 程序发给 T510，板子用自己的时钟执行发射和采集。射频输出用 DAC0、DAC1，接示波器的 50 Ω 输入口或合适的 50 Ω 负载。要给 ADC 一个已知输入，可以把信号源调到 ADC 允许的输入电平后接 ADC0。裸板测试期间，外部射频功放、线圈和梯度设备保持断开。

## 板端启动一次

1. 同学在运行 MRI4ALL 的电脑上用 `ipconfig`（Windows）或 `ip -4 addr`（Linux）查看连实验路由器的网卡。记下完整的 IPv4。T510 在本次实验用 `192.168.2.99`。启动脚本询问的是同学电脑的地址。
2. 用 MobaXterm 登录 T510。把 `T510_MRI4ALL_RF_scope.zip` 拖进左侧 `/home/xilinx/`。等上一轮采集结束，在运行旧服务的那个窗口按 `Ctrl+C`。下面的命令解压到独立目录。

```bash
cd /home/xilinx
unzip -o T510_MRI4ALL_RF_scope.zip -d T510_MRI4ALL_RF_scope
cd T510_MRI4ALL_RF_scope
bash start.sh
```

3. 在 `MRI4ALL computer IPv4:` 后输入第 1 步的地址。提示 `sudo` 密码时输入板端密码。等日志出现 `SERVER_READY profile=rf-scope`，保持窗口打开。启动只加载固件和等待请求。此后每次扫描由同学操作。在这个窗口按 `Ctrl+C` 可以停止服务。

## 同学从 MRI4ALL 操作

同学把 MaRCoS 的目标设为 `192.168.2.99:11111`。组内这版客户端在导入时读取 `scanner_ip`，改地址后需重新启动使用它的序列进程。编译时使用 T510 的 122.88 MHz 时序时钟。板上的射频中心设为 400.228300 MHz，客户端使用相对这个中心的数字本振偏移。裸板选择软件启动的 RF/ADC 序列，创建 `Experiment` 时用 `init_gpa=False`。

首次联调请用包里的 `sequences/fid.seq`（20 µs 射频脉冲、2 µs 预热）。组内这份 MRI4ALL 源码的默认 FID 按钮使用 200 µs 射频脉冲，并传入 100 µs 预热，已超过该固件的 33.33 µs 发射门限。其通用 `run_pulseq` 路径还会调用梯度初始化。同学若用自己的 MRI4ALL 序列入口，应确认门宽、设 `init_gpa=False` 并关闭梯度校准。若暂时无法改界面，直接在同学的电脑运行下面的命令即可通过同一套 MaRCoS 客户端完成首测。

普通 MRI4ALL 的 `Experiment.run()` 按标准协议返回启用的逻辑接收通道。要在电脑上取得全部八个物理输入，使用包中 `run_seq_rx8` 扩展。八路采集共享 RX0 的采样时序。在电脑解压后的目录运行，最后一条命令会实际执行一发，每次要用新的输出文件名。

```powershell
.\pc.cmd bench\check_marcos_link.py 192.168.2.99
.\mri.cmd sequences\fid.seq --board 192.168.2.99 --rf-scope --fire --output fid_bench_001.npz
```

若 MRI4ALL 运行在 Linux，请在实际运行采集服务的主机或容器中激活它的 Python 环境，在同一解压目录运行下面两行。新建的独立 Python 环境可先执行 `python -m pip install -r requirements-pc.txt` 安装电脑端依赖。

```bash
python -B bench/check_marcos_link.py 192.168.2.99
python -B bench/run_mri_sequence.py sequences/fid.seq --board 192.168.2.99 --rf-scope --fire --output fid_bench_001.npz
```

第一条只查询状态，应显示 `rf-scope`、`J24 required = False` 和 `Ready for RF/ADC sequence: True`。随包 FID 的预期结果是一个接收窗、八路各 512 个复数点。换 `sequences\spin_echo.seq` 可测两枚射频脉冲和随后的接收窗。两种序列测试的都是收发时序，接入 ADC 的信号由台架接线决定。

## 你在自己电脑看日志

启动服务的 MobaXterm 窗口直接显示日志。也可以另开一个到同一块板的 SSH 窗口，运行以下命令，独立观察同学的每一次扫描。

```bash
tail -n 50 -F /home/xilinx/T510_MRI4ALL_RF_scope/logs/rf-scope.log
```

| 日志 | 怎么看 |
| --- | --- |
| `SERVER_READY` | 板端初始化和状态检查通过，服务在 11111 端口等待客户端。|
| `CONNECTED peer=…` | 这里是板端实际看到的来源 IP 和端口。只有这一行时，电脑可能只做了连接检查。|
| `PEER_REJECTED` | 到达板子的来源 IP 与启动时填写的地址不同。核对 `peer` 和 `allowed_client`，确认是同学后用正确地址重启服务。|
| `SCAN_REQUEST` | 板端收到了序列。`scan` 是本次服务运行中的扫描编号，`sha256` 是收到指令的指纹，可与打包客户端打印的 `program_sha256` 对照。协议传来的是指令字节，序列文件名、排队任务和图像在同学的电脑上查看。|
| `SCAN_START` | 序列通过检查，已交给板端执行。实际射频波形可用示波器确认。|
| `SCAN_DONE` | 板端采集过程已返回。`dma_windows` 是接到的窗数，`dma_samples_per_channel` 是每个物理通道的点数。八路扩展另列 `returned_channels`，普通协议列 `rx0_samples` 和 `rx1_samples`。电脑是否保存成功看客户端。|
| `SCAN_REJECTED`、`SCAN_FAILED`、`REPLY_ERROR` | 分别表示执行前拒绝、执行过程失败、返回错误。查看同一扫描编号的 `reason` 或同一连接的 `errors`。|

时间戳是板子系统时钟的 UTC。日志追加到本次安装目录，单个文件约 2 MiB 时轮转，最多保留三份旧日志。在看日志的窗口按 `Ctrl+C` 只退出跟踪。若点击扫描时连 `CONNECTED` 都没有，核对同学使用的服务地址、端口，以及 MRI4ALL 是否选择了本地仿真或仍在排队。

## 没有梯度板时测试带梯度的序列

默认模式接受改变了幅度、脉宽、间隔或接收窗的 RF/ADC 程序，也接受纯接收。单个发射门最长 4096 个时序时钟，约 33.33 µs，包含预热。收发重叠、需要等待外部触发、默认模式下请求梯度输出时，服务会返回原因。固件把 J24 的发射门、触发输出和梯度引脚维持在固定状态，示波器测射频波形请接 DAC。

要在台架检查 GRE 的发射和开窗，在当前采集结束后停止服务，进入同一目录执行 `bash start.sh rf-scope-timing`，仍然填写同学的 IPv4。这个模式保留梯度指令占用的时序，同时屏蔽对梯度硬件的写入。日志会记录 `GRADIENT_WORDS_MASKED`，客户端会收到无物理梯度的提示。可用包内 `cartesian_gre.seq` 或 `cartesian_gre_32.seq` 检查窗数和每窗点数。此模式的 ADC 记录没有空间编码。

本包使用已有的 DAC0/DAC1 裸板固件和板上的 PYNQ Python 环境。日志和可变 RF 序列是此次新增的服务功能。连接功放、线圈、梯度系统或磁体后的实验使用有外部联锁的整机配置。
