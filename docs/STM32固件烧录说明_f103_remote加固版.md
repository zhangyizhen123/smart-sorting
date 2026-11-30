# STM32 固件烧录说明（f103_remote 加固版，2026-11-29）

要烧的文件：`firmware/f103_remote/release/f103_remote_hardened_20261129b.hex`（同目录 `.bin` 内容相同，起始地址 0x08000000；SHA256 见 `SHA256SUMS.txt`）。
回退用的原固件：`stm32_snapshot/f103_remote/f103_remote.hex`。

`20261129b` 在 `20261129` 的基础上加了第 5 条「未对零锁定」（2026-11-29 撞墙事故后加，见 `docs/实机事故记录.md`）；没加锁的 `20261129` 版留作对照，不要再烧。

指令格式没有变，MaixCAM 上的 app 不用改（标定和抓取 app 已能识别第 5 条的新回包并提示对零）。改动有五处：

1. 上电后串口不再发 READY，一直保持静默，收到第一条合法指令（例如心跳 `?`）才开始回包。3 秒内没有合法指令就重新静默。这样 STM32 先上电、MaixCAM 后上电也不会打断 U-Boot，算是 bootdelay 修法之外的第二道保险。
2. `GX`、`GH`、`JX`、`JY` 等待到位的时间算上了加减速，`DONE` 会比原来晚一些才回。例如走 50 mm，原来等 0.93 s，现在等 1.39 s。
3. 按住连续点动（`JGX±`、`JGY±`）改成每段 5 mm 分段走，位置按实际发出的步数累加，不再用"时间 × 速度"估算。松手（`JGS`）后不刹车，当前这段走完就停，所以松手后最多再走 5 mm。实际速度约 11 mm/s，比原来慢。
4. MD 模式 3 秒收不到指令就停机，这条保留。
5. **未对零锁定**：上电或复位后，在收到 `ZH` 之前，`GX` 和 `GH` 一律回 `ERR,NOZERO`、不发起运动；点动（`JX`/`JY`/`JG*`）照常可用，用来把夹爪移到零点标记。新增 `ZQ` 查询，回 `ZQ,0`（未对零）或 `ZQ,1`（已对零）。原因：没有限位开关，复位后记账的 (0,0) 只是复位那一刻夹爪恰好所在的位置，直接走坐标可能撞墙。

另外修了 `PK,1067` 永远回 `ERR` 的问题，并新增 `WK,千分比` 和 `WK?`，用来现场调整加减速等待时间（第 4 步会用到）。

## 1. 准备（三选一，推荐 A）

| 方式 | 需要 | 接线 |
|---|---|---|
| **A. ST-Link + STM32CubeProgrammer**（推荐） | ST-Link V2（几十元的蓝色小棒就行），电脑装 [STM32CubeProgrammer](https://www.st.com/en/development-tools/stm32cubeprog.html)（免费，需注册 ST 账号） | ST-Link 的 SWDIO→PA13、SWCLK→PA14、GND→GND、3.3V→3.3V（板子已另外供电时，3.3V 可以不接） |
| B. 原来的 Keil 工程 | 原来烧录用的 Keil 工程和下载器 | 和原来一样 |
| C. USB 转 TTL 串口下载 | CH340 或 CP2102 模块，FlyMcu 或 STM32CubeProgrammer 的 UART 模式 | **先拔掉 MaixCAM 的 A28、A29 两根线**。USB-TTL 的 TX→PA10、RX→PA9、GND→GND。BOOT0 跳到 1，按复位，烧完再把 BOOT0 跳回 0 |

烧录前，**24 V 驱动器电源先断开**，只给 STM32 和逻辑部分供电，避免烧录或复位时电机乱动。

## 2. 先备份板上现有固件（方式 A）

1. 打开 STM32CubeProgrammer，右上角选 ST-LINK，点 Connect。
2. 左侧点 "Memory & File editing"，地址填 `0x08000000`，大小填 `0x10000`，点 Read。
3. 点 Read 旁边的下拉菜单，选 "Save As"，保存成 `f103_remote_板上备份_日期.hex`。
4. 如果读出来全是 `FF` 或者提示读保护，就不用备份了，回退直接用仓库里的原 hex。

## 3. 烧录

- **方式 A**：左侧点 "Erasing & Programming"。File path 选 `f103_remote_hardened_20261129b.hex`，勾上 "Verify programming" 和 "Run after programming"，点 Start Programming。看到 "File download complete" 和 "Verification OK" 就成功了。
- **方式 B**：在 Keil 工程里用 `firmware/f103_remote/f103_remote_main.c` 替换原来的 main.c，再把同目录的 `f103_logic.c` 加进工程、`f103_logic.h` 放在同一个文件夹。在 Options → C/C++ 里勾选 C99，然后编译、Download。新文件是 UTF-8 编码，Keil 里中文注释会显示乱码，但不影响编译。
- **方式 C**：FlyMcu 选好串口，波特率 115200，选 hex 文件，勾选"校验"，点"开始编程"。烧完把 BOOT0 跳回 0，按复位，再把 MaixCAM 的线接回去。

## 4. 烧完怎么检查（从简单到复杂）

1. **确认是新固件**：用串口助手（115200 8N1，发送时加换行）连 PA9/PA10。上电后应该**什么都不显示**，原固件会显示 READY。发 `?` 回 `READY`，发 `WK?` 回 `WK,1000`，发 `ZQ` 回 `ZQ,0`，发 `GX,0,0` 回 `ERR,NOZERO`（电机不动）。对零（`ZH`）之后 `ZQ` 回 `ZQ,1`。
2. **开机顺序**：接回 MaixCAM，先给 STM32 上电，再给 MaixCAM 上电。MaixCAM 应该能正常进桌面，不会卡在开机界面。
3. **到位时间**（先对零：`MD`、把夹爪对准零点标记、`ZH`；升降停在安全高度，软限位保持开启 `LM1`）：
   - 用手机录像，同时拍到天车滑块和 STM32 板上的 PC13 指示灯。灯在等待到位期间亮着，熄灭的同时发 `DONE`。
   - 依次发 `GX,500,0`、`GX,0,0`、`GX,1500,800`、`GX,0,0`。
   - 每次都应该是滑块先停稳，灯再熄灭。如果灯灭的时候滑块还在动，就发 `WK,1500` 再试一遍，还不够就继续调大，最大 5000。如果滑块停稳后灯还要亮很久，可以调小到 `WK,700`。
   - `WK` 断电后会恢复成 1000。调出合适的数值后告诉 Claude，写进固件默认值。
4. **连续点动**：在 super_remote 里按住 X+ 两秒后松手。滑块松手后最多再走 5 mm 就停。然后发 `PS`，读数应和尺子量的位移一致，误差在 1 mm 内。

## 5. 回退

如果出现异常，比如电机不动、不回包、开机卡住，就按第 3 步的方法，改烧 `stm32_snapshot/f103_remote/f103_remote.hex` 或第 2 步保存的备份。烧完后一切和原来一样。

## 6. 技术说明（给开发者）

- 源码在 `firmware/f103_remote/`。`f103_remote_main.c` 是板上快照转成 UTF-8 后修改的；`f103_logic.c/.h` 是和硬件无关的逻辑，包括静默门、加减速耗时、分段点动和心跳判定。
- 构建：`cd firmware/f103_remote && make spl && make`。用的是 arm-none-eabi-gcc 13.2.1（Ubuntu 24.04 的 `gcc-arm-none-eabi 15:13.2.rel1-2` + `libnewlib-arm-none-eabi`；同一份源码用它重编 `20261129` 版，hex 与仓库里的逐字节一致。xPack 13.2.1-1.1 编出的不一样，不要用） 和 STM32F10x 标准外设库 v3.5，库由 `fetch_spl.sh` 下载并钉死在 GitHub 镜像的固定提交上，不放进仓库。同一份源码重复构建，hex 完全相同。
- 测试：`make test` 跑纯逻辑测试；`make sim` 用假外设把整个主循环跑起来，覆盖上电静默、未对零锁定、GX 到位时间、点动计数、点动中途 GX、心跳停机、重新静默、急停打断点动，以及 PK/WK 指令。
- **未经证实的假设**：PD42S1 的加速度参数含义没有资料。等待时间按"每 (256 − accel) × 50 µs 提速 1 RPM"估算，这是常见闭环步进驱动的约定。在 accel = 180、120 RPM 时，从静止加到全速约 456 ms。这个数必须用第 4 步第 3 项实测确认，用 `WK` 修正。
- 急停 `ST` 打断点动时会立即刹车，被打断那一段的位移按时间比例估算，误差不超过 5 mm。急停后建议重新对零（`ZH`）。
- 转盘（`TS`、`RT`）的等待逻辑没有改。
