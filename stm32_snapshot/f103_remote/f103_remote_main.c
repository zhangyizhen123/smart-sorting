/**
  ******************************************************************************
  * @file    main.c
  * @brief   相机遥控三轴: X / Y 天车  +  底部转盘每次 60°   (STM32F103C8T6)
  *
  *  架构:  MaixCAM2 (触屏遥控) --UART0--> STM32 --UART2/3--> 三台 PD42S1
  *
  *  ============================== 接 线 ==============================
  *   相机 -> STM32
  *      MaixCAM2 A28 (U0T) --> STM32 PA10 (USART1_RX)
  *      MaixCAM2 A29 (U0R) --> STM32 PA9  (USART1_TX)
  *      MaixCAM2 GND       --> STM32 GND
  *
  *   X 轴 (地址 01) + 转盘 (地址 03)  共用一路
  *      STM32 PA2 (USART2_TX) --> X 驱动器 R/B/L  和  转盘驱动器 R/B/L  (并联)
  *      STM32 PA3 (USART2_RX) --> 两台驱动器的 T/A/H 都不接 (只发不收)
  *
  *   Y 轴 (地址 01) 独立一路
  *      STM32 PB10 (USART3_TX) --> Y 驱动器 R/B/L
  *      STM32 PB11 (USART3_RX) --> Y 驱动器 T/A/H   (接不接都行)
  *
  *   电源: 三台驱动器 V+ 接 24V, GND 接 24V 负极, 并且和 STM32 共地
  *
  *   同一条串口总线上的驱动器地址必须不同。
  *      USART2: X = 01, 转盘 = 03      USART3: Y = 01
  *
  *  ========================= 相机 -> STM32 协议 =========================
  *   115200 8N1, 每条指令以 \n 结尾, 单位 0.1mm
  *      JX+10 / JX-10    X 相对点动 1.0mm
  *      JY+10 / JY-10    Y 相对点动 1.0mm
  *      RT+1  / RT-1     转盘 +60° / -60°
  *      TS3              转盘走到第 3 格 (0~5, 最近方向)
  *      GH               XY 回零 (走回 0,0)
  *      ZH               当前位置记为 0 点
  *      PS               查询位置
  *      ST               急停(锁存, 发 MD 解除)
  *      MD / AT          手动(遥控) / 自动(拒绝点动) 模式
  *      ?               心跳 (手动模式下 3 秒没指令自动停机)
  *
  *   STM32 -> 相机:  READY / OK / DONE / ERR / POS,x,y,slot
  *
  *  ===================== 加固版改动 (2026-11-29, 仓库版) =====================
  *   基于板上 f103_remote 快照 (stm32_snapshot/f103_remote/), 指令格式不变, 只改了:
  *   1) 上电串口静默: 不再发 READY; 收到第一条合法指令才回包, 3 秒没有合法指令重新静默.
  *      静默期间的非法行(MaixCAM 开机日志)既不执行也不回 ERR, 防止打断 U-Boot.
  *   2) X/Y 等待时间计入加减速斜坡(f1_move_ms), DONE 在模型时间 + 250ms 后才回;
  *      斜坡比例 WK,<千分比> 可现场调, WK? 查询.
  *   3) 连续点动 JG 改为分段(每段 5mm)相对移动, 位置 = 实际发出的计数之和;
  *      JGS 松手不再刹车, 当前段走完即停(最多再走 5mm).
  *   4) MD 模式 3 秒无指令停机保留.
  *   5) 修 PK,<千分比> 永远回 ERR 的问题(原来是整串比较).
  *   与硬件无关的逻辑在 f103_logic.c, 主机测试 test_f103_logic.c.
  *
  *  ============================== 说 明 ================================
  *   1) X/Y 用 0xF3 相对运动 + 本机记账, 不依赖驱动器零点
  *   2) 转盘 60° 用"余数滚动": 6 次正好 51200, 长期不累积误差
  *   3) 转盘若是 A4988/TB6600 脉冲型, 把 TURNTABLE_PULSE 改成 1
  ******************************************************************************
  */

#include "stm32f10x.h"
#include <string.h>

#include "f103_logic.h"

/* ============================== 1. 参数 ============================== */

#define COUNTS_PER_REV    51200          /* PD42S1 位置单位: 一圈 */

#define ADDR_X            0x01u
#define ADDR_Y            0x01u            /* Y 在独立的 USART3 上, 地址用 01(与 X 同地址不冲突); 存档名: 12月13日_ Y轴地址1 */
#define ADDR_TT           0x03u

#define XY_RPM            120u           /* X/Y 速度 (双路分压供电后恢复双轴同速) */
#define XY_ACCEL          115u           /* X/Y 加减速 0~255 (略柔于 140 兼顾快与稳) */
#define XY_STAGGER_MS     30u            /* X/Y 双轴同时走时微错峰启动间隔(ms) */
#define TT_RPM            8u             /* 实测最优默认速度 8 RPM (60度约 1.55s, 含250ms停稳刹车) */
#define TT_ACCEL          180u           /* 实测最优默认加减速档: 180 */
#define TT_DEG            60u            /* 每格 60 度 */
#define TT_FIN_CNT        0              /* 0 = 不分两段: 全程单段恒定速度走到位 */
#define TT_FIN_RPM        1u             /* 两段式收尾: 1 RPM = 6 度/s, 最后约 7 度用 1.17s 爬进去 */

/* 到位立刻刹车: 末段(慢速贴合)走完的瞬间就发 0xFC, 而不是等 TT_WaitMs(t+t/2+300)
 * 多等的那 400~500ms 正好是自激震荡成形的时间, 所以必须提前刹. */
#define TT_BRAKE_NOW      1              /* 1 = 转完发 0xFC 刹车(屏幕显示"刹车"、抱死、不自激); 0 = 编译关闭 */
#define TT_BRAKE_MARGIN_MS 250u          /* 默认刹车前停稳等待(ms), 运行时可用 TB,<0|1>,<ms> 调整 */

/* 0 = 闭环相对(0xF3,双向); 1 = 开环相对(0xE2); 2 = 闭环绝对(0xF2,单向正转递增,零累积误差).
 * 运行时可用 TMODE,0 / TMODE,1 / TMODE,2 立即切换(重启恢复此默认值). */
#define TT_MODE_DEFAULT   2u

/* 首次转盘动作前自动写入驱动器内存的实测 PID (不发上电帧, 保持上电静默; 运行时 TPID 可覆盖) */
#define TT_PID_INIT_EN    1
#define TT_PID_INIT_P     550u
#define TT_PID_INIT_I     0u
#define TT_PID_INIT_D     700u

/* 开机自动"减半增益"试验: 接好 PA3 后读 0x27, 把 P/I/D 各减半写回 0x63(不保存).
 * 用于验证"阻尼不足"是否由 PID 增益引起. 恢复出厂: 断电重启(写入不保存). */
#define TT_PID_AUTOSOFT   0
#define TT_PID_SOFT_NUM   1u
#define TT_PID_SOFT_DEN   2u

/* 读不到 PID 时的盲写值(来自手册示例 P=300 I=30 D=380 的一半).
 * 不保存(不发 0x04) -> 断电即恢复出厂, 可安全试错. */
#define TT_PID_BLIND      0
#define TT_PID_BLIND_P    150u
#define TT_PID_BLIND_I    15u
#define TT_PID_BLIND_D    190u           /* 刹车余量(ms): 只补串口帧时间+抖动; 80 太快(刹晚会先起震) */

#define SOFT_LIMIT_10     2800           /* XY 软限位 0 ~ 280.0mm (单位 0.1mm) */
#define LIM_FREE_10       3000           /* 关掉软限位后可走范围: +/-300.0mm */
#define WAIT_MARGIN_MS    250u           /* 等运动到位的余量 */

/* 按住连动 (2026-11-29 改): 分段相对移动, 每段走完再发下一段, 松手后当前段走完即停;
 * 位置 = 实际发给驱动器的计数之和, 不再按"时间 x 速度"估算 */
#define JOG_RPM           120u           /* 连动速度 */
#define JOG_ACCEL         180u           /* 连动加减速 */
#define JOG_CHUNK_10      50             /* 每段 5.0mm: 松手后最多再走这么远 */
#define JOG_GAP_MS        80u            /* 每段模型时间之外的余量 */

/* 等待时间里的加减速斜坡比例(千分比), WK 指令可改; 0 = 和原固件一样不算斜坡 */
#define RAMP_SCALE_DEFAULT 1000u

/* 手动模式 3 秒无指令 -> 停机: 见 f103_logic.h 的 F1_LINK_TIMEOUT_MS */

/* 回零: 先快速接近, 最后 HOME_FAST_10 换低速压进去, 避免撞极限和嗡叫 */
#define HOME_FAST_10      80             /* 最后 8.0mm 开始低速 */
#define HOME_SLOW_RPM     50u            /* 低速段速度(约 4.2mm/s) */
#define HOME_SLOW_ACCEL   60u

/* 1 = 转盘用脉冲型驱动器 (A4988/TB6600); 0 = 转盘也是 PD42S1 串口 */
#define TURNTABLE_PULSE   0

#if (TURNTABLE_PULSE == 1)
#define TT_PULSES_PER_REV 3200           /* 细分 16 时: 200*16 */
#define TT_FREQ_HZ        2000u
#define TT_DIR_POS        1
#endif

/* 一圈走多少 mm (实测: 2 圈 = 7.3mm -> 3.65) */
#define MM_PER_REV_X     36.5f          /* 一圈走多少 mm (实测: 屏幕 10.0 -> 实际约 10cm) */
#define MM_PER_REV_Y     36.5f          /* 一圈走多少 mm (同上, Y 请复核) */

/* 0.1mm 对应多少个位置单位 */
#define CNT_PER_MM10_X    ((int32_t)(COUNTS_PER_REV / MM_PER_REV_X / 10.0f + 0.5f))
#define CNT_PER_MM10_Y    ((int32_t)(COUNTS_PER_REV / MM_PER_REV_Y / 10.0f + 0.5f))

#define LED_PORT   GPIOC
#define LED_PIN    GPIO_Pin_13

/* ============================== 2. 基础 ============================== */

/* 用 TIM4 做 1ms 时基(SysTick 在 stm32f10x_it.c 里已经被占用了) */
static volatile uint32_t s_ms = 0u;


void Sv_Tick(void);              /* 舵机斜坡, 实现在 5b 段 */
void TIM4_IRQHandler(void)
{
    if (TIM_GetITStatus(TIM4, TIM_IT_Update) != RESET)
    {
        TIM_ClearITPendingBit(TIM4, TIM_IT_Update);
        s_ms++;
        Sv_Tick();
    }
}

static void Tick_Init(void)
{
    TIM_TimeBaseInitTypeDef tb;
    NVIC_InitTypeDef        nvic;

    RCC_APB1PeriphClockCmd(RCC_APB1Periph_TIM4, ENABLE);

    tb.TIM_Prescaler         = 72u - 1u;        /* 1MHz */
    tb.TIM_Period            = 1000u - 1u;      /* 1kHz -> 1ms */
    tb.TIM_ClockDivision     = TIM_CKD_DIV1;
    tb.TIM_CounterMode       = TIM_CounterMode_Up;
    tb.TIM_RepetitionCounter = 0;
    TIM_TimeBaseInit(TIM4, &tb);

    TIM_ClearFlag(TIM4, TIM_FLAG_Update);
    TIM_ITConfig(TIM4, TIM_IT_Update, ENABLE);

    nvic.NVIC_IRQChannel                   = TIM4_IRQn;
    nvic.NVIC_IRQChannelPreemptionPriority = 2;
    nvic.NVIC_IRQChannelSubPriority        = 2;
    nvic.NVIC_IRQChannelCmd                = ENABLE;
    NVIC_Init(&nvic);

    TIM_Cmd(TIM4, ENABLE);
}

static void DelayMs(uint32_t ms)
{
    uint32_t t0 = s_ms;

    while ((s_ms - t0) < ms)
    {
    }
}

static int32_t Abs32(int32_t v)
{
    return (v < 0) ? -v : v;
}


/* X/Y 运动的等待时间(ms, 不含余量): 匀速 + 加减速斜坡, 见 f103_logic.c */
static uint32_t s_ramp_scale = RAMP_SCALE_DEFAULT;

static uint32_t XyWaitMs(int32_t counts, uint32_t rpm, uint8_t accel)
{
    return f1_move_ms(counts, rpm, accel, s_ramp_scale, COUNTS_PER_REV);
}

static void Led_Init(void)
{
    GPIO_InitTypeDef g;

    RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOC, ENABLE);

    g.GPIO_Pin   = LED_PIN;
    g.GPIO_Mode  = GPIO_Mode_Out_PP;
    g.GPIO_Speed = GPIO_Speed_2MHz;
    GPIO_Init(LED_PORT, &g);

    GPIO_SetBits(LED_PORT, LED_PIN);        /* 低电平亮 */
}

static void Led_On(void)  { GPIO_ResetBits(LED_PORT, LED_PIN); }
static void Led_Off(void) { GPIO_SetBits(LED_PORT, LED_PIN); }

/* ============================== 3. 串口 ============================== */

#define RXBUF_SIZE  256

static volatile uint8_t  s_rx[RXBUF_SIZE];
static volatile uint16_t s_rx_head = 0u;
static volatile uint16_t s_rx_tail = 0u;
static volatile uint8_t  s_rx_drop = 0u;   /* 1=缓冲满, 丢弃到下一个换行, 防止半个命令被解析 */

static void Uart_SendBuf(USART_TypeDef *u, const uint8_t *p, uint8_t n)
{
    uint8_t i;

    for (i = 0u; i < n; i++)
    {
        while (USART_GetFlagStatus(u, USART_FLAG_TXE) == RESET) { }
        USART_SendData(u, p[i]);
    }
    while (USART_GetFlagStatus(u, USART_FLAG_TC) == RESET) { }
}

static void Uart_InitAll(void)
{
    GPIO_InitTypeDef  g;
    USART_InitTypeDef u;
    NVIC_InitTypeDef  nvic;

    RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOA | RCC_APB2Periph_GPIOB |
                           RCC_APB2Periph_USART1, ENABLE);
    RCC_APB1PeriphClockCmd(RCC_APB1Periph_USART2 | RCC_APB1Periph_USART3, ENABLE);

    g.GPIO_Speed = GPIO_Speed_50MHz;

    /* USART1: PA9 TX / PA10 RX  -> 相机 */
    g.GPIO_Pin = GPIO_Pin_9;  g.GPIO_Mode = GPIO_Mode_AF_PP;        GPIO_Init(GPIOA, &g);
    g.GPIO_Pin = GPIO_Pin_10; g.GPIO_Mode = GPIO_Mode_IN_FLOATING;  GPIO_Init(GPIOA, &g);

    /* USART2: PA2 TX / PA3 RX  -> X(01) + 转盘(03) */
    g.GPIO_Pin = GPIO_Pin_2;  g.GPIO_Mode = GPIO_Mode_AF_PP;        GPIO_Init(GPIOA, &g);
    g.GPIO_Pin = GPIO_Pin_3;  g.GPIO_Mode = GPIO_Mode_IN_FLOATING;  GPIO_Init(GPIOA, &g);

    /* USART3: PB10 TX / PB11 RX -> Y(01) */
    g.GPIO_Pin = GPIO_Pin_10; g.GPIO_Mode = GPIO_Mode_AF_PP;        GPIO_Init(GPIOB, &g);
    g.GPIO_Pin = GPIO_Pin_11; g.GPIO_Mode = GPIO_Mode_IN_FLOATING;  GPIO_Init(GPIOB, &g);

    u.USART_BaudRate            = 115200;
    u.USART_WordLength          = USART_WordLength_8b;
    u.USART_StopBits            = USART_StopBits_1;
    u.USART_Parity              = USART_Parity_No;
    u.USART_HardwareFlowControl = USART_HardwareFlowControl_None;
    u.USART_Mode                = USART_Mode_Rx | USART_Mode_Tx;

    USART_Init(USART1, &u);
    USART_Init(USART2, &u);
    USART_Init(USART3, &u);

    USART_ITConfig(USART1, USART_IT_RXNE, ENABLE);
    nvic.NVIC_IRQChannel                   = USART1_IRQn;
    nvic.NVIC_IRQChannelPreemptionPriority = 1;
    nvic.NVIC_IRQChannelSubPriority        = 1;
    nvic.NVIC_IRQChannelCmd                = ENABLE;
    NVIC_Init(&nvic);

    /* USART2 收: 读转台驱动器回包(PA3 接驱动器 TX) */
    USART_ITConfig(USART2, USART_IT_RXNE, ENABLE);
    nvic.NVIC_IRQChannel                   = USART2_IRQn;
    nvic.NVIC_IRQChannelPreemptionPriority = 2;
    nvic.NVIC_IRQChannelSubPriority        = 2;
    nvic.NVIC_IRQChannelCmd                = ENABLE;
    NVIC_Init(&nvic);

    USART_Cmd(USART1, ENABLE);
    USART_Cmd(USART2, ENABLE);
    USART_Cmd(USART3, ENABLE);
}

void USART1_IRQHandler(void)
{
    uint16_t sr = USART1->SR;

    if ((sr & (USART_FLAG_RXNE | USART_FLAG_ORE)) != 0u)
    {
        uint8_t c = (uint8_t)USART_ReceiveData(USART1);
        if ((sr & USART_FLAG_RXNE) != 0u)
        {
            if (s_rx_drop != 0u)
            {
                /* 缓冲曾经满过: 丢掉一切直到换行, 保证不会解析半截命令 */
                if (c == 0x0Au) { s_rx_drop = 0u; }
            }
            else
            {
                uint16_t next = (uint16_t)((s_rx_head + 1u) % RXBUF_SIZE);

                if (next != s_rx_tail)
                {
                    s_rx[s_rx_head] = c;
                    s_rx_head = next;
                }
                else
                {
                    s_rx_drop = 1u;
                }
            }
        }
    }
}

static int16_t Rx_Get(void)
{
    uint8_t c;

    if (s_rx_head == s_rx_tail)
    {
        return -1;
    }
    c = s_rx[s_rx_tail];
    s_rx_tail = (uint16_t)((s_rx_tail + 1u) % RXBUF_SIZE);
    return (int16_t)c;
}

/* ---- USART2 接收: 读转台驱动器回包 (需把驱动器 T/A/H(TX) 接到 PA3) ---- */
#define TT_RX_SIZE   96
static volatile uint8_t s_t2[TT_RX_SIZE];
static volatile uint8_t s_t2_head = 0u;
static volatile uint8_t s_t2_tail = 0u;

void USART2_IRQHandler(void)
{
    uint16_t sr = USART2->SR;

    if ((sr & (USART_FLAG_RXNE | USART_FLAG_ORE)) != 0u)
    {
        uint8_t c = (uint8_t)USART_ReceiveData(USART2);
        if ((sr & USART_FLAG_RXNE) != 0u)
        {
            uint8_t next = (uint8_t)((s_t2_head + 1u) % TT_RX_SIZE);
            if (next != s_t2_tail)
            {
                s_t2[s_t2_head] = c;
                s_t2_head = next;
            }
        }
    }
}

static uint8_t PutInt(char *b, uint8_t k, int32_t v)
{
    char     tmp[12];
    uint8_t  n = 0u;
    uint8_t  i;
    uint32_t u;

    u = (v < 0) ? (uint32_t)(-(int64_t)v) : (uint32_t)v;
    do
    {
        tmp[n] = (char)('0' + (uint8_t)(u % 10u));
        u /= 10u;
        n++;
    } while ((u != 0u) && (n < 10u));

    if (v < 0) { b[k] = '-'; k++; }
    for (i = 0u; i < n; i++) { b[k] = tmp[n - 1u - i]; k++; }
    b[k] = 0;
    return k;
}

static void Reply(const char *s)
{
    Uart_SendBuf(USART1, (const uint8_t *)s, (uint8_t)strlen(s));
}

/* ========================= 4. PD42S1 私有协议 ========================= */
/*   帧: 0xC5 | 地址 | 功能码 | 数据... | 校验 | 0x5C                    */
/*   校验 = (0xC5 + 地址 + 功能码 + 所有数据) & 0xFF                     */

static void Pd42_Frame(USART_TypeDef *u, uint8_t addr, uint8_t func,
                       const uint8_t *d, uint8_t n)
{
    uint8_t buf[32];   /* 原来 16: 0x63 写 PID 有 12 字节数据, 帧长 17, 会越界 */
    uint8_t i;
    uint8_t sum = (uint8_t)(0xC5u + addr + func);

    buf[0] = 0xC5u;
    buf[1] = addr;
    buf[2] = func;

    for (i = 0u; i < n; i++)
    {
        buf[3u + i] = d[i];
        sum = (uint8_t)(sum + d[i]);
    }
    buf[3u + n] = sum;
    buf[4u + n] = 0x5Cu;

    Uart_SendBuf(u, buf, (uint8_t)(n + 5u));
}

/* 无参数指令: 使能 / 清故障 / 解除堵转 / 立即停止 */
static void Pd42_NoData(USART_TypeDef *u, uint8_t addr, uint8_t func)
{
    uint8_t d[1];

    d[0] = 0u;
    Pd42_Frame(u, addr, func, d, 0u);
    DelayMs(4u);
}


/* 发一帧给转台驱动器并等回包(PDxxS1 私有协议).
 * 回包: C5 | 地址 | 功能码 | data... | CHECKSUM | 5C, data[0] = 结果码(0x01 成功)
 * 成功返回数据字节数(含结果码), 失败返回 0. */
static uint8_t Tt_Query(uint8_t code, const uint8_t *d, uint8_t dn, uint8_t *out, uint8_t maxn)
{
    uint8_t  buf[32];
    uint8_t  n = 0u;
    uint8_t  c;
    uint8_t  i;
    uint8_t  sum;
    uint32_t t0;

    s_t2_tail = s_t2_head;

    Pd42_Frame(USART2, ADDR_TT, code, (uint8_t *)d, dn);

    t0 = s_ms;
    while ((s_ms - t0) < 30u)              /* 30ms 足够: 回包约 2ms */
    {
        if (s_t2_head == s_t2_tail) { continue; }

        c = s_t2[s_t2_tail];
        s_t2_tail = (uint8_t)((s_t2_tail + 1u) % TT_RX_SIZE);

        if ((n == 0u) && (c != 0xC5u)) { continue; }
        if (n < (uint8_t)sizeof(buf)) { buf[n] = c; }
        n++;
        if ((n >= 6u) && (c == 0x5Cu)) { break; }
        if (n >= (uint8_t)sizeof(buf)) { return 0u; }
    }

    if ((n < 6u) || (buf[n - 1u] != 0x5Cu)) { return 0u; }
    if ((buf[0] != 0xC5u) || (buf[1] != ADDR_TT) || (buf[2] != code)) { return 0u; }

    sum = 0u;
    for (i = 0u; i < (uint8_t)(n - 2u); i++) { sum = (uint8_t)(sum + buf[i]); }
    if (sum != buf[n - 2u]) { return 0u; }

    if ((uint8_t)(n - 5u) > maxn) { return 0u; }
    for (i = 0u; i < (uint8_t)(n - 5u); i++) { out[i] = buf[3u + i]; }
    return (uint8_t)(n - 5u);
}

#if 0   /* 0xFA 使能控制: 面板「使能设置=保持有效」把它锁死了, 现不用; 保留作参考 */
/* 使能控制: 0xFA | 1 字节 (0x00 = 使能, 0x01 = 失能/松开)
 * 上电默认失能 -> 手可以随便转; 上位机开始夹取(MD/运动)后使能并一直保持. */
static void Pd42_Enable(USART_TypeDef *u, uint8_t addr, uint8_t on)
{
    uint8_t d[1];

    d[0] = (on != 0u) ? 0x00u : 0x01u;
    Pd42_Frame(u, addr, 0xFAu, d, 1u);
    DelayMs(4u);
}

#endif

/* 写位置环 PID: 0x63 | P(4B) | I(4B) | D(4B)   (PDxxS1 手册 5.3.22; 示例 P=300 I=30 D=380) */
static void Pd42_WritePid(USART_TypeDef *u, uint8_t addr,
                          uint32_t kp, uint32_t ki, uint32_t kd)
{
    uint8_t d[12];

    d[0]  = (uint8_t)((kp >> 24) & 0xFFu); d[1]  = (uint8_t)((kp >> 16) & 0xFFu);
    d[2]  = (uint8_t)((kp >>  8) & 0xFFu); d[3]  = (uint8_t)( kp        & 0xFFu);
    d[4]  = (uint8_t)((ki >> 24) & 0xFFu); d[5]  = (uint8_t)((ki >> 16) & 0xFFu);
    d[6]  = (uint8_t)((ki >>  8) & 0xFFu); d[7]  = (uint8_t)( ki        & 0xFFu);
    d[8]  = (uint8_t)((kd >> 24) & 0xFFu); d[9]  = (uint8_t)((kd >> 16) & 0xFFu);
    d[10] = (uint8_t)((kd >>  8) & 0xFFu); d[11] = (uint8_t)( kd        & 0xFFu);

    Pd42_Frame(u, addr, 0x63u, d, 12u);
    DelayMs(4u);
}

/* 相对运动: 0xF3 | 方向 | 加速度 | 速度(2B,RPM) | 位置单位(4B,大端) */
static void Pd42_MoveRel(USART_TypeDef *u, uint8_t addr, int32_t delta,
                         uint32_t rpm, uint8_t accel)
{
    uint8_t  d[8];
    uint32_t n = (uint32_t)Abs32(delta);

    d[0] = (delta < 0) ? 1u : 0u;          /* 0=正转 1=反转 */
    d[1] = accel;
    d[2] = (uint8_t)((rpm >> 8) & 0xFFu);
    d[3] = (uint8_t)( rpm       & 0xFFu);
    d[4] = (uint8_t)((n >> 24) & 0xFFu);
    d[5] = (uint8_t)((n >> 16) & 0xFFu);
    d[6] = (uint8_t)((n >>  8) & 0xFFu);
    d[7] = (uint8_t)( n        & 0xFFu);

    Pd42_Frame(u, addr, 0xF3u, d, 8u);
    DelayMs(4u);
}

/* 开环相对位置: 0xE2 | 方向 | 加速度 | 速度(2B,RPM) | 位置单位(4B,大端)
 * 帧和 0xF3 一样, 但【不做闭环 PID 纠偏】-> 运动过程中不会自激震荡. */
static void Pd42_MoveRelOpen(USART_TypeDef *u, uint8_t addr, int32_t delta,
                             uint32_t rpm, uint8_t accel)
{
    uint8_t  d[8];
    uint32_t n = (uint32_t)Abs32(delta);

    d[0] = (delta < 0) ? 1u : 0u;
    d[1] = accel;
    d[2] = (uint8_t)((rpm >> 8) & 0xFFu);
    d[3] = (uint8_t)( rpm       & 0xFFu);
    d[4] = (uint8_t)((n >> 24) & 0xFFu);
    d[5] = (uint8_t)((n >> 16) & 0xFFu);
    d[6] = (uint8_t)((n >>  8) & 0xFFu);
    d[7] = (uint8_t)( n        & 0xFFu);

    Pd42_Frame(u, addr, 0xE2u, d, 8u);
    DelayMs(4u);
}

/* 绝对位置: 0xF2 | 方向 | 加速度 | 速度(2B,RPM) | 目标位置(4B,大端)
 * !! 实测: 驱动器把位置字段当【无符号】, 只能发 >= 0 的值, 负数会变成 42 亿 -> 一直转
 *    所以绝对位置只给"只朝正方向转"的转盘用(计数单调递增, 永远 >= 0);
 *    X/Y 有负半区(Y 是 -50~+90mm), 必须用相对移动。 */
static void Pd42_MoveAbs(USART_TypeDef *u, uint8_t addr, int32_t pos,
                         uint32_t rpm, uint8_t accel, uint8_t dir)
{
    uint8_t  d[8];
    uint32_t n;

    if (pos < 0) { return; }           /* 防御: 绝不给驱动器发负数 */
    n = (uint32_t)pos;

    d[0] = dir;
    d[1] = accel;
    d[2] = (uint8_t)((rpm >> 8) & 0xFFu);
    d[3] = (uint8_t)( rpm       & 0xFFu);
    d[4] = (uint8_t)((n >> 24) & 0xFFu);
    d[5] = (uint8_t)((n >> 16) & 0xFFu);
    d[6] = (uint8_t)((n >>  8) & 0xFFu);
    d[7] = (uint8_t)( n        & 0xFFu);

    Pd42_Frame(u, addr, 0xF2u, d, 8u);
    DelayMs(4u);
}


/* ====================== 5. 转盘 (串口或脉冲) ====================== */

#if (TURNTABLE_PULSE == 1)

static void TT_Init(void)
{
    GPIO_InitTypeDef        g;
    TIM_TimeBaseInitTypeDef tb;
    TIM_OCInitTypeDef       oc;

    RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOA | RCC_APB2Periph_GPIOB, ENABLE);
    RCC_APB1PeriphClockCmd(RCC_APB1Periph_TIM3, ENABLE);

    g.GPIO_Pin = GPIO_Pin_6;  g.GPIO_Mode = GPIO_Mode_AF_PP;  g.GPIO_Speed = GPIO_Speed_50MHz;
    GPIO_Init(GPIOA, &g);
    g.GPIO_Pin = GPIO_Pin_7;  g.GPIO_Mode = GPIO_Mode_Out_PP;
    GPIO_Init(GPIOA, &g);
    g.GPIO_Pin = GPIO_Pin_0;  g.GPIO_Mode = GPIO_Mode_Out_PP;
    GPIO_Init(GPIOB, &g);

    GPIO_ResetBits(GPIOB, GPIO_Pin_0);      /* EN 低 = 使能 */

    tb.TIM_Prescaler         = 72u - 1u;                       /* 1MHz */
    tb.TIM_Period            = (1000000u / TT_FREQ_HZ) - 1u;
    tb.TIM_ClockDivision     = TIM_CKD_DIV1;
    tb.TIM_CounterMode       = TIM_CounterMode_Up;
    tb.TIM_RepetitionCounter = 0;
    TIM_TimeBaseInit(TIM3, &tb);

    oc.TIM_OCMode      = TIM_OCMode_PWM1;
    oc.TIM_OutputState = TIM_OutputState_Enable;
    oc.TIM_Pulse       = (1000000u / TT_FREQ_HZ) / 2u;
    oc.TIM_OCPolarity  = TIM_OCPolarity_High;
    TIM_OC1Init(TIM3, &oc);
    TIM_OC1PreloadConfig(TIM3, TIM_OCPreload_Enable);
    TIM_ARRPreloadConfig(TIM3, DISABLE);
    TIM_Cmd(TIM3, DISABLE);
}

static void TT_MovePulses(int32_t steps)
{
    uint32_t n;
    uint32_t sent = 0u;

    if (steps == 0)
    {
        return;
    }

    if (steps > 0)
    {
        GPIO_WriteBit(GPIOA, GPIO_Pin_7, TT_DIR_POS ? Bit_SET : Bit_RESET);
        n = (uint32_t)steps;
    }
    else
    {
        GPIO_WriteBit(GPIOA, GPIO_Pin_7, TT_DIR_POS ? Bit_RESET : Bit_SET);
        n = (uint32_t)(-steps);
    }

    DelayMs(2u);

    TIM_Cmd(TIM3, DISABLE);
    TIM_SetCounter(TIM3, 0u);
    TIM_ClearFlag(TIM3, TIM_FLAG_Update);
    TIM_Cmd(TIM3, ENABLE);

    while (sent < n)
    {
        if (TIM_GetFlagStatus(TIM3, TIM_FLAG_Update) != RESET)
        {
            TIM_ClearFlag(TIM3, TIM_FLAG_Update);
            sent++;
        }
    }
    TIM_Cmd(TIM3, DISABLE);
}

#endif

static int32_t s_slot    = 0;      /* 当前格位 0~5 */

/* d > 0 正转 d 个 60°, d < 0 反转; 6 次正好一圈 */
/* 运行时可调的转盘参数(默认取上面的宏); TP/TG 指令可改, 不用重新烧录 */
static uint32_t s_tt_rpm     = TT_RPM;
static uint32_t s_tt_acc     = TT_ACCEL;
static int32_t  s_tt_fin_cnt = (int32_t)TT_FIN_CNT;
static uint32_t s_tt_fin_rpm = TT_FIN_RPM;

static int32_t s_tt_rem  = 0;              /* 格位余数: 6 格累计正好一圈(51200), 零累积误差 */
static int32_t s_tt_abs  = 0;              /* 绝对位置模式(0xF2)累计目标计数(恒 >= 0) */
static uint8_t s_tt_mode = TT_MODE_DEFAULT;/* 0=闭环相对0xF3, 1=开环相对0xE2, 2=闭环绝对0xF2 */
static uint8_t s_tt_abs_synced  = 0u;      /* 1 = 驱动器绝对坐标已与 s_tt_abs 同步 */
static uint8_t s_tt_pid_applied = 0u;      /* 1 = 本次上电已写入过转盘 PID(默认或手动 TPID) */

#if (TT_BRAKE_NOW == 1)
static uint8_t  s_tt_braked   = 0u;                /* 1 = 已发 0xFC 刹车, 下次转位前先 0xFB 解除 */
static uint8_t  s_tt_brake_en = 0u;                /* 0 = 默认不到位自动 0xFC 刹车(实测开刹车会引起回退/累积误差); 1 = 开启 */
static uint32_t s_tt_brake_ms = TT_BRAKE_MARGIN_MS;/* 到位后额外停稳等待(ms), TB 指令可调 */
#endif


/* 按"格"相对移动: d > 0 正转, d < 0 反转; 6 格正好一圈.
 * 用【相对位置】而不是绝对位置: 正反转都可以, 不用担心绝对坐标变负.
 * 余数滚动: 每格 51200/6 = 8533.33, 先乘后除再滚动余数, 走 6 格累计正好 51200. */
static void TT_MoveSlots(int32_t d)
{
#if (TURNTABLE_PULSE == 1)
    int32_t num;
    int32_t step;

    if (d == 0) { return; }

    num  = s_tt_rem + d * (int32_t)TT_PULSES_PER_REV;
    step = (num >= 0) ? ((num + 3) / 6) : ((num - 3) / 6);
    s_tt_rem = num - step * 6;

    Led_On();
    TT_MovePulses(step);
    Led_Off();

    s_slot = (s_slot + d) % 6;
    if (s_slot < 0) { s_slot += 6; }
#else
    int32_t  num;
    int32_t  step;
    int32_t  eff_d;
    int32_t  target;
    uint32_t ms;

    (void)s_tt_fin_cnt;      /* 两段式已停用, 参数保留给 TG 指令写入 */
    (void)s_tt_fin_rpm;

    if (d == 0) { return; }

    /* 绝对位置模式(0xF2)只朝正方向递增, 防止给驱动器发负数跑飞, 且消除累积误差 */
    eff_d = d;
    if (s_tt_mode == 2u)
    {
        eff_d = eff_d % 6;
        if (eff_d < 0) { eff_d += 6; }
        if (eff_d == 0) { return; }
    }

    Led_On();

#if (TT_BRAKE_NOW == 1)
    if (s_tt_braked != 0u)
    {
        Pd42_NoData(USART2, ADDR_TT, 0xFBu);   /* 解除上一次的刹车 */
        s_tt_braked = 0u;
    }
#endif

#if (TT_PID_INIT_EN == 1)
    if (s_tt_pid_applied == 0u)
    {
        Pd42_WritePid(USART2, ADDR_TT,
                      (uint32_t)TT_PID_INIT_P,
                      (uint32_t)TT_PID_INIT_I,
                      (uint32_t)TT_PID_INIT_D);
        DelayMs(10u);
        s_tt_pid_applied = 1u;
    }
#endif

    if ((s_tt_mode == 2u) && (s_tt_abs_synced == 0u))
    {
        Pd42_NoData(USART2, ADDR_TT, 0xF8u);   /* 首次绝对定位前先同步清零驱动器当前位置, 防重启不同步跑飞 */
        DelayMs(10u);
        s_tt_abs = 0;
        s_tt_rem = 0;
        s_tt_abs_synced = 1u;
    }

    num  = s_tt_rem + eff_d * (int32_t)COUNTS_PER_REV;
    step = (num >= 0) ? ((num + 3) / 6) : ((num - 3) / 6);
    s_tt_rem = num - step * 6;

    if (step == 0) { Led_Off(); return; }

    /* 等待时间先算好(串口发帧也要占时间, 否则会刹早); 不与 X/Y 的 WK 耦合 */
#if (TT_BRAKE_NOW == 1)
    ms = f1_move_ms(step, s_tt_rpm, (uint8_t)s_tt_acc, RAMP_SCALE_DEFAULT, COUNTS_PER_REV) + s_tt_brake_ms;
#else
    ms = f1_move_ms(step, s_tt_rpm, (uint8_t)s_tt_acc, RAMP_SCALE_DEFAULT, COUNTS_PER_REV) + TT_BRAKE_MARGIN_MS;
#endif

    if (s_tt_mode == 2u)
    {
        target = s_tt_abs + step;
        if (target < 0) { target = step; }     /* 绝对安全兜底: 绝不发负数 */
        Pd42_MoveAbs(USART2, ADDR_TT, target, s_tt_rpm, (uint8_t)s_tt_acc, 0u);  /* 0xF2 绝对闭环 */
        s_tt_abs = target;
    }
    else if (s_tt_mode == 1u)
    {
        Pd42_MoveRelOpen(USART2, ADDR_TT, step, s_tt_rpm, (uint8_t)s_tt_acc);    /* 0xE2 开环 */
    }
    else
    {
        Pd42_MoveRel(USART2, ADDR_TT, step, s_tt_rpm, (uint8_t)s_tt_acc);        /* 0xF3 相对闭环 */
    }

    DelayMs(ms);

#if (TT_BRAKE_NOW == 1)
    if (s_tt_brake_en != 0u)
    {
        Pd42_NoData(USART2, ADDR_TT, 0xFCu);       /* 到位刹车(屏幕显示刹车, 抱死, 不自激) */
        s_tt_braked = 1u;
    }
#endif

    Led_Off();

    s_slot = (s_slot + eff_d) % 6;
    if (s_slot < 0) { s_slot += 6; }
#endif
}

/* 走到第 n 格: 相对模式走就近方向(<=3 格); 绝对模式(0xF2)单向正转(1..5 格), 零累积误差 */
static void TT_GotoSlot(int32_t n)
{
    int32_t d;

    if ((n < 0) || (n > 5)) { return; }
    if (n == s_slot)        { return; }

    d = n - s_slot;
    if (s_tt_mode == 2u)
    {
        if (d <= 0) { d += 6; }
    }
    else
    {
        if (d >  3) { d -= 6; }
        if (d < -3) { d += 6; }
    }

    TT_MoveSlots(d);
}

/* ============ 5b. 三路舵机 (PCA9685, I2C: PB6=SCL / PB7=SDA) ============ */
/* 信号输出: PCA9685 的 CH0 / CH1 / CH2 (由 I2C 写寄存器产生脉冲, 不占定时器)
 *   CH0 = 上层旋转    CH1 = 中间升降    CH2 = 下层夹爪
 * 原 TIM3(PA6/PA7/PB0) 已释放, 引脚空出来了
 *
 * 标准航模舵机的定义(唯一可信的约定):
 *   帧周期 20ms (50Hz), 每帧一个 500~2500us 的正脉冲, 高电平宽度决定指令
 *   180° 定位舵机 : 脉宽 -> 角度    1000us≈0°, 1500us≈90°, 2000us≈180°
 *   360° 连续旋转 : 脉宽 -> 转速/方向  1500us≈停止, 离 1500 越远越快, 过 1500 换向
 *                   它不是定位器件, 给"角度"没有意义, 只能给"速度"
 *   脉宽 0        : 该路不发脉冲 -> 舵机收不到信号 -> 线圈不出力
 *
 * 本模块只做"脉宽 -> 引脚"一件事; 360° 的真实停止点(很多颗不是准 1500)、
 * 死区、速度档、180° 的角度换算, 全部在相机端做, 所以调参不用再烧 STM32。
 * 注意: 用舵机时 TURNTABLE_PULSE 必须为 0, 否则 TIM3 被转盘脉冲占用 */

#define SV_N        3u
#define SV_MIN_US   500u
#define SV_MAX_US   2500u
#define SV_SLEW     2u          /* 下落及夹爪斜坡: 2us/ms (~0.3s) */
#define SV_SLEW_UP  1u          /* 抬升交替 1/2us/ms = 1.5us/ms (~0.4s, 兼顾速度与防掉压) */

/* 上电时给 CH2(升降 180° 舵机) 的保持脉宽: 180° 舵机没有脉冲不出力, 升降臂会掉;
 * CH1/CH3 上电仍不发脉冲. 若你的升降中位不在 1500, 改这个数 */
#define SV_BOOT_US2 1500u

static volatile uint16_t s_sv_cur[SV_N]; /* 当前实际输出(us), 0 = 无脉冲 */
static volatile uint16_t s_sv_tgt[SV_N]; /* 目标输出(us),   0 = 无脉冲 */

/* ---- 软件 I2C (PB6=SCL, PB7=SDA, 开漏输出) ---- */
#define I2C_PORT      GPIOB
#define I2C_SCL_PIN   GPIO_Pin_6
#define I2C_SDA_PIN   GPIO_Pin_7
#define PCA_ADDR      0x40u          /* PCA9685 默认地址 */

/* I2C 是"主循环 + 1ms 定时中断"两处都会用的共享总线, 必须互斥:
 * 主循环做传输时临时关掉 TIM4 中断, 否则中断里的舵机刷新会把帧插进来 -> 串帧 */
static void I2C_Lock(void)
{
    TIM_ITConfig(TIM4, TIM_IT_Update, DISABLE);
}

static void I2C_Unlock(void)
{
    TIM_ITConfig(TIM4, TIM_IT_Update, ENABLE);
}

static void I2C_Delay(void)
{
    volatile uint32_t i;
    for (i = 0u; i < 20u; i++) { }
}

static void I2C_InitPins(void)
{
    GPIO_InitTypeDef g;

    RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOB, ENABLE);

    g.GPIO_Pin   = I2C_SCL_PIN | I2C_SDA_PIN;
    g.GPIO_Speed = GPIO_Speed_50MHz;
    g.GPIO_Mode  = GPIO_Mode_Out_OD;
    GPIO_Init(I2C_PORT, &g);
    GPIO_SetBits(I2C_PORT, I2C_SCL_PIN | I2C_SDA_PIN);
}

static void I2C_Scl(uint8_t v)
{
    if (v != 0u) { GPIO_SetBits(I2C_PORT, I2C_SCL_PIN); }
    else         { GPIO_ResetBits(I2C_PORT, I2C_SCL_PIN); }
}

static void I2C_Sda(uint8_t v)
{
    if (v != 0u) { GPIO_SetBits(I2C_PORT, I2C_SDA_PIN); }
    else         { GPIO_ResetBits(I2C_PORT, I2C_SDA_PIN); }
}

static uint8_t I2C_SdaRead(void)
{
    return (GPIO_ReadInputDataBit(I2C_PORT, I2C_SDA_PIN) != 0u) ? 1u : 0u;
}

static void I2C_Start(void)
{
    I2C_Sda(1u); I2C_Delay();
    I2C_Scl(1u); I2C_Delay();
    I2C_Sda(0u); I2C_Delay();
    I2C_Scl(0u); I2C_Delay();
}

static void I2C_Stop(void)
{
    I2C_Sda(0u); I2C_Delay();
    I2C_Scl(1u); I2C_Delay();
    I2C_Sda(1u); I2C_Delay();
}

/* 返回 0 = 收到应答 */
static uint8_t I2C_WriteByte(uint8_t b)
{
    uint8_t i;
    uint8_t ack;

    for (i = 0u; i < 8u; i++)
    {
        I2C_Sda((uint8_t)(((b & 0x80u) != 0u) ? 1u : 0u));
        I2C_Delay();
        I2C_Scl(1u); I2C_Delay();
        I2C_Scl(0u); I2C_Delay();
        b = (uint8_t)(b << 1);
    }

    I2C_Sda(1u); I2C_Delay();
    I2C_Scl(1u); I2C_Delay();
    ack = I2C_SdaRead();
    I2C_Scl(0u); I2C_Delay();

    return ack;
}

static uint8_t I2C_ReadByte(uint8_t ack)
{
    uint8_t i;
    uint8_t b = 0u;

    I2C_Sda(1u);
    for (i = 0u; i < 8u; i++)
    {
        I2C_Delay();
        I2C_Scl(1u); I2C_Delay();
        b = (uint8_t)(b << 1);
        if (I2C_SdaRead() != 0u) { b = (uint8_t)(b | 1u); }
        I2C_Scl(0u);
    }

    I2C_Sda((ack != 0u) ? 0u : 1u);     /* 0 = 应答(还要继续读) */
    I2C_Delay(); I2C_Scl(1u); I2C_Delay();
    I2C_Scl(0u); I2C_Delay();
    I2C_Sda(1u);

    return b;
}

static void Pca_Write(uint8_t reg, uint8_t val)
{
    I2C_Lock();
    I2C_Start();
    I2C_WriteByte((uint8_t)(PCA_ADDR << 1));
    I2C_WriteByte(reg);
    I2C_WriteByte(val);
    I2C_Stop();
    I2C_Unlock();
}

/* 读一个寄存器; 返回 0 表示没有应答(没接板子/线错/地址错) */
static uint8_t Pca_Read(uint8_t reg, uint8_t *out)
{
    uint8_t ok = 0u;

    I2C_Lock();
    I2C_Start();
    if (I2C_WriteByte((uint8_t)(PCA_ADDR << 1)) == 0u)
    {
        I2C_WriteByte(reg);
        I2C_Start();
        if (I2C_WriteByte((uint8_t)((PCA_ADDR << 1) | 1u)) == 0u)
        {
            *out = I2C_ReadByte(0u);
            ok = 1u;
        }
    }
    I2C_Stop();
    I2C_Unlock();

    return ok;
}

/* 一路输出: us=0 表示关掉这一路脉冲(PCA9685 的 FULL-OFF 位)
 * 一次事务写 4 个寄存器(靠 MODE1 的自动递增), 比 4 次事务快 4 倍 */
static uint32_t s_pca_scale = 1067u;   /* 脉宽比例校准(千分比): 实测板子周期 18.75ms -> 需要 x1.067 */

static void Pca_SetUs(uint8_t ch, uint16_t us)
{
    uint8_t  base;
    uint8_t  offl;
    uint8_t  offh;
    uint16_t off;

    if (ch > 15u) { return; }
    base = (uint8_t)(0x06u + 4u * ch);

    if (us == 0u)
    {
        offl = 0u;
        offh = 0x10u;                  /* bit4 = FULL OFF */
    }
    else
    {
        off = (uint16_t)((((uint64_t)us * 4096ull * (uint64_t)s_pca_scale) + 10000000ull) / 20000000ull);
        if (off > 4095u) { off = 4095u; }
        offl = (uint8_t)(off & 0xFFu);
        offh = (uint8_t)((off >> 8) & 0x0Fu);
    }

    I2C_Lock();
    I2C_Start();
    I2C_WriteByte((uint8_t)(PCA_ADDR << 1));
    I2C_WriteByte(base);               /* LEDn_ON_L */
    I2C_WriteByte(0u);                 /* ON_L  = 0 */
    I2C_WriteByte(0u);                 /* ON_H  = 0 */
    I2C_WriteByte(offl);               /* OFF_L */
    I2C_WriteByte(offh);               /* OFF_H */
    I2C_Stop();
    I2C_Unlock();
}

/* PCA9685 初始化: 50Hz, 自动递增, 唤醒 */
static void Pca_Init(void)
{
    I2C_InitPins();

    Pca_Write(0x00u, 0x10u);           /* MODE1: SLEEP=1 (写预分频前必须睡) */
    Pca_Write(0xFEu, 121u);            /* PRE_SCALE: 25MHz/(4096x50)-1 = 121 -> 50Hz */
    Pca_Write(0x00u, 0x20u);           /* MODE1: AI=1, 唤醒 */
    DelayMs(3u);                       /* 等内部振荡器稳定(>500us) */
}

static void Sv_Write(uint8_t ch, uint16_t us)
{
    s_sv_cur[ch] = us;
    Pca_SetUs(ch, us);
}

static void Servo_Init(void)
{
    uint8_t ch;

    Pca_Init();

    for (ch = 0u; ch < SV_N; ch++)
    {
        s_sv_cur[ch] = 0u;
        s_sv_tgt[ch] = 0u;
    }

    /* 上电默认: CH1(旋转)/CH3(夹爪) 不发脉冲; CH2(升降 180°) 立刻给保持位,
     * 否则升降舵机无脉冲不出力, 机械臂会掉下来 */
    s_sv_cur[1] = SV_BOOT_US2;
    s_sv_tgt[1] = SV_BOOT_US2;

    for (ch = 0u; ch < SV_N; ch++)
    {
        Pca_SetUs(ch, (ch == 1u) ? SV_BOOT_US2 : 0u);
    }
}

/* 设某一路的目标脉宽; us == 0 表示关掉这一路脉冲 */
static void Sv_Set(uint8_t ch, uint16_t us)
{
    if (ch >= SV_N) { return; }

    if (us != 0u)
    {
        if (us < SV_MIN_US) { us = SV_MIN_US; }
        if (us > SV_MAX_US) { us = SV_MAX_US; }
    }

    s_sv_tgt[ch] = us;
    if (us == 0u) { Sv_Write(ch, 0u); }     /* 关脉冲立即生效 */
}

/* 每 1ms 由 TIM4 中断调用: 输出按 SV_SLEW 逼近目标, 避免舵机猛跳抽动 */
void Sv_Tick(void)
{
    uint8_t ch;

    for (ch = 0u; ch < SV_N; ch++)
    {
        uint16_t cur = s_sv_cur[ch];
        uint16_t tgt = s_sv_tgt[ch];
        uint16_t step;

        if (cur == tgt) { continue; }
        if (tgt == 0u)  { Sv_Write(ch, 0u); continue; }
        if (cur == 0u)  { Sv_Write(ch, tgt); continue; }

        if (tgt > cur)
        {
            /* 升降(ch==1)向上抬升取平均 1.5us/ms (0.4s), 其余取 2us/ms (0.3s) */
            step = (ch == 1u) ? (((s_ms & 1u) != 0u) ? (uint16_t)SV_SLEW : (uint16_t)SV_SLEW_UP) : (uint16_t)SV_SLEW;
            cur = (uint16_t)(cur + step);
            if (cur > tgt) { cur = tgt; }
        }
        else
        {
            cur = (uint16_t)(cur - SV_SLEW);
            if (cur < tgt) { cur = tgt; }
        }
        Sv_Write(ch, cur);
    }
}

/* 回 "SV,<ch1>,<ch2>,<ch3>": 三路当前实际输出脉宽(0 = 无脉冲) */
static void ReplySv(void)
{
    char    buf[32];
    uint8_t i = 0u;
    uint8_t k;
    char    tmp[6];

    buf[i++] = 'S'; buf[i++] = 'V';
    for (k = 0u; k < SV_N; k++)
    {
        uint16_t v = s_sv_cur[k];
        uint8_t  m = 0u;

        do { tmp[m++] = (char)('0' + (v % 10u)); v /= 10u; } while (v > 0u);
        buf[i++] = ',';
        while (m > 0u) { buf[i++] = tmp[--m]; }
    }
    buf[i++] = '\n';
    buf[i]   = 0;
    Reply(buf);
}
/* ============================ 6. 运动控制 ============================ */

static int32_t s_x_cnt = 0;        /* X 位置(驱动器计数) */
static int32_t s_y_cnt = 0;        /* Y 位置(驱动器计数) */
static F1Jog    s_jog;             /* 连动状态(分段), 见 f103_logic.h */

static void JogStop(void);
static void JogAbort(void);
static uint8_t s_lim = 1u;         /* 1=软限位 ON(用下面的分轴范围) 0=OFF(+-LIM_FREE) */

/* 分轴软限位, 单位 0.1mm, 允许负值; 运行时可用 SL 指令改:
 *   SL,<xlo>,<xhi>,<ylo>,<yhi>     例: SL,0,250,-100,100 */
static int32_t s_xlo10 = 0;         /* X 下限 0mm */
static int32_t s_xhi10 = 1930;      /* X 上限 193.0mm (实测 0~193mm) */
static int32_t s_ylo10 = -500;      /* Y 下限 -50.0mm (实测 -5cm) */
static int32_t s_yhi10 = 900;       /* Y 上限 +90.0mm (实测 +9cm) */

/* 软限位上下界(单位: 驱动器计数) */
static int32_t LimXLo(void) { return s_lim ? (s_xlo10 * CNT_PER_MM10_X) : (-LIM_FREE_10 * CNT_PER_MM10_X); }
static int32_t LimXHi(void) { return s_lim ? (s_xhi10 * CNT_PER_MM10_X) : ( LIM_FREE_10 * CNT_PER_MM10_X); }
static int32_t LimYLo(void) { return s_lim ? (s_ylo10 * CNT_PER_MM10_Y) : (-LIM_FREE_10 * CNT_PER_MM10_Y); }
static int32_t LimYHi(void) { return s_lim ? (s_yhi10 * CNT_PER_MM10_Y) : ( LIM_FREE_10 * CNT_PER_MM10_Y); }

static uint8_t s_auto = 0u;        /* 0=手动(上电就可用, 遥控器不用先发 MD); 1=自动等待 */
static uint8_t s_ever_cmd = 0u;     /* 1 = 上电后收到过至少一条合法指令(超时保护只在收过指令后才生效, 避免上电 3 秒就发 0xFC 引起欠压) */
static uint8_t s_estop = 0u;
static uint8_t s_link_lost = 0u;       /* 急停锁存 */

static void StopAll(void)
{
    JogAbort();
    Pd42_NoData(USART2, ADDR_X,  0xFCu);
    Pd42_NoData(USART3, ADDR_Y,  0xFCu);
#if (TURNTABLE_PULSE == 0)
    Pd42_NoData(USART2, ADDR_TT, 0xFCu);
#if (TT_BRAKE_NOW == 1)
    s_tt_braked = 1u;
#endif
#else
    TIM_Cmd(TIM3, DISABLE);
#endif
}

/* 按"驱动器计数"走 XY, 指定速度/加减速: X/Y 同时联动到位(带微错峰启动) */
static void XY_MoveCntS(int32_t cx, int32_t cy, uint32_t rpm, uint8_t accel)
{
    uint32_t tx = 0u;
    uint32_t ty = 0u;
    uint32_t t;

    if (cx != 0)
    {
        tx = XyWaitMs(cx, rpm, accel);
        Pd42_MoveRel(USART2, ADDR_X, cx, rpm, accel);
        if (cy != 0)
        {
            DelayMs(XY_STAGGER_MS);
            tx = (tx > XY_STAGGER_MS) ? (tx - XY_STAGGER_MS) : 0u;
        }
    }
    if (cy != 0)
    {
        ty = XyWaitMs(cy, rpm, accel);
        Pd42_MoveRel(USART3, ADDR_Y, cy, rpm, accel);
    }

    t = (tx > ty) ? tx : ty;
    if (t != 0u)
    {
        Led_On();
        DelayMs(t + WAIT_MARGIN_MS);
        Led_Off();
    }
}

/* 默认速度版本 */
static void XY_MoveCnt(int32_t cx, int32_t cy)
{
    XY_MoveCntS(cx, cy, XY_RPM, (uint8_t)XY_ACCEL);
}

/* 连动的记账同步到 s_x_cnt / s_y_cnt */
static void JogSync(void)
{
    if (s_jog.axis == 0u) { s_x_cnt = s_jog.pos; }
    else                  { s_y_cnt = s_jog.pos; }
}

/* 主循环调用: 上一段走完就记账; 还按着就发下一段 */
static void JogTick(void)
{
    int32_t d;

    if (!f1_jog_busy(&s_jog)) { return; }

    d = f1_jog_poll(&s_jog, s_ms);
    JogSync();
    if (d != 0)
    {
        if (s_jog.axis == 0u) { Pd42_MoveRel(USART2, ADDR_X, d, JOG_RPM, (uint8_t)JOG_ACCEL); }
        else                  { Pd42_MoveRel(USART3, ADDR_Y, d, JOG_RPM, (uint8_t)JOG_ACCEL); }
        f1_jog_sent(&s_jog, d, s_ms,
                    XyWaitMs(d, JOG_RPM, (uint8_t)JOG_ACCEL) + JOG_GAP_MS);
    }
    if (f1_jog_busy(&s_jog)) { Led_On(); } else { Led_Off(); }
}

/* 松手 / 要发别的运动之前: 不刹车, 等正在走的那一段走完(最多一段 5mm), 记账准确 */
static void JogStop(void)
{
    if (!f1_jog_busy(&s_jog)) { return; }

    f1_jog_release(&s_jog);
    DelayMs(f1_jog_remaining_ms(&s_jog, s_ms));
    (void)f1_jog_poll(&s_jog, s_ms);
    JogSync();
    Led_Off();
}

/* 急停: 立即刹车, 被打断的那一段按时间占比估算(误差不超过一段) */
static void JogAbort(void)
{
    uint8_t ax;

    if (!f1_jog_busy(&s_jog)) { return; }

    ax = s_jog.axis;
    if (ax == 0u) { Pd42_NoData(USART2, ADDR_X, 0xFCu); }
    else          { Pd42_NoData(USART3, ADDR_Y, 0xFCu); }

    (void)f1_jog_abort(&s_jog, s_ms);
    JogSync();

    /* 0xFC 会让驱动器停在"刹车"状态, 不清掉下一次就不动; 0xFB 清除状态 */
    DelayMs(20u);
    if (ax == 0u) { Pd42_NoData(USART2, ADDR_X, 0xFBu); }
    else          { Pd42_NoData(USART3, ADDR_Y, 0xFBu); }
    Led_Off();
}
/* ============================ 7. 指令解析 ============================ */

static int32_t ParseInt(const char **pp)
{
    const char *s = *pp;
    int32_t v = 0;
    uint8_t neg = 0u;

    while (*s == ' ') { s++; }
    if ((*s == '+') || (*s == '-'))
    {
        neg = (uint8_t)(*s == '-');
        s++;
    }
    while ((*s >= '0') && (*s <= '9'))
    {
        v = v * 10 + (*s - '0');
        s++;
    }
    *pp = s;
    return neg ? -v : v;
}

static void ReplyPos(void)
{
    char    buf[40];
    uint8_t i = 0u;
    uint8_t k;
    int32_t vals[3];
    uint8_t n;

    vals[0] = s_x_cnt / CNT_PER_MM10_X;
    vals[1] = s_y_cnt / CNT_PER_MM10_Y;
    vals[2] = s_slot;

    buf[i++] = 'P'; buf[i++] = 'O'; buf[i++] = 'S';

    for (n = 0u; n < 3u; n++)
    {
        int32_t t = vals[n];
        char    tmp[12];
        uint8_t m = 0u;

        buf[i++] = (n == 0u) ? ',' : ',';
        if (t < 0) { buf[i++] = '-'; t = -t; }
        do {
            tmp[m++] = (char)('0' + (t % 10));
            t /= 10;
        } while ((t > 0) && (m < 11u));
        for (k = m; k > 0u; k--)
        {
            buf[i++] = tmp[k - 1u];
        }
    }
    buf[i++] = '\n';
    buf[i]   = 0;
    Reply(buf);
}

/* 走到 X/Y 的指定记账位置(计数).
 * 用"相对移动 + 方向字节", 不用 0xF2 绝对位置: 实测驱动器把绝对位置当【无符号】,
 * 目标为负数时会变成 42 亿的巨值 -> 一直转不停 (转盘反向就是这个坑).
 * X/Y 同时联动走到位. */
static void GoAbsCnt(int32_t cx, int32_t cy)
{
    int32_t dx = cx - s_x_cnt;
    int32_t dy = cy - s_y_cnt;

    XY_MoveCnt(dx, dy);

    s_x_cnt = cx;
    s_y_cnt = cy;
}


static void Handle(char *line)
{
    const char *p;

    if (strcmp(line, "?") == 0)
    {
        Reply("READY\n");
        return;
    }

    if (s_estop != 0u)
    {
        if ((strcmp(line, "MD") == 0) || (strcmp(line, "md") == 0))
        {
            s_estop = 0u;
            s_auto  = 0u;
            Pd42_NoData(USART2, ADDR_X,  0xFBu);   /* 清刹车/堵转/失能, 不发 0xFA(会使驱动器显示异常) */
            Pd42_NoData(USART3, ADDR_Y,  0xFBu);
            Reply("OK\n");
        }
        else if ((strcmp(line, "EN") == 0) || (strcmp(line, "en") == 0))
        {
            s_estop = 0u;
            Pd42_NoData(USART2, ADDR_X,  0xFBu);   /* 清刹车/堵转/失能, 不发 0xFA(会使驱动器显示异常) */
            Pd42_NoData(USART3, ADDR_Y,  0xFBu);
            Reply("OK\n");
        }

        else if ((strcmp(line, "PS") == 0) || (strcmp(line, "ps") == 0))
        {
            ReplyPos();
        }
        else
        {
            Reply("ERR\n");
        }
        return;
    }

    /* 查询 */
    if ((strcmp(line, "PS") == 0) || (strcmp(line, "ps") == 0))
    {
        ReplyPos();
        return;
    }
    /* WK,<千分比>: X/Y 等待时间里加减速斜坡的比例(默认 1000, 0 = 不算斜坡, 与原固件相同)
     * WK? 查询 -> WK,<千分比>. 实测发现 DONE 早于实际停稳就调大, 见烧录说明 */
    if (((line[0] == 'W') || (line[0] == 'w')) && ((line[1] == 'K') || (line[1] == 'k')))
    {
        int32_t v;
        char    buf[16];
        uint8_t k = 0u;
        char    tmp[6];
        uint8_t m = 0u;
        uint32_t sc;

        if (line[2] == '?')
        {
            sc = s_ramp_scale;
            buf[k++] = 'W'; buf[k++] = 'K'; buf[k++] = ',';
            do { tmp[m++] = (char)('0' + (sc % 10u)); sc /= 10u; } while (sc > 0u);
            while (m > 0u) { buf[k++] = tmp[--m]; }
            buf[k++] = '\n'; buf[k] = 0;
            Reply(buf);
            return;
        }
        p = line + 2;
        while (*p == ',') { p++; }
        v = ParseInt(&p);
        if ((v < 0) || (v > 5000)) { Reply("ERR\n"); return; }
        s_ramp_scale = (uint32_t)v;
        Reply("OK\n");
        return;
    }

    /* 软限位开关: LM0 关(可自由挪到角上) / LM1 开 / LM? 查询 */
    if (((line[0] == 'L') || (line[0] == 'l')) && ((line[1] == 'M') || (line[1] == 'm')))
    {
        if (line[2] == '0') { s_lim = 0u; Reply("OK\n"); return; }
        if (line[2] == '1') { s_lim = 1u; Reply("OK\n"); return; }
        Reply(s_lim ? "LM1\n" : "LM0\n");
        return;
    }

    /* 设分轴软限位: SL,<xlo>,<xhi>,<ylo>,<yhi>   单位 0.1mm, 允许负值
     * 例: SL,0,250,-100,100   -> X 0~25.0mm, Y -10.0~10.0mm */
    if (((line[0] == 'S') || (line[0] == 's')) && ((line[1] == 'L') || (line[1] == 'l')))
    {
        int32_t a;
        int32_t b;
        int32_t c;
        int32_t e;

        p = line + 2;
        while (*p == ',') { p++; }
        a = ParseInt(&p);
        while (*p == ',') { p++; }
        b = ParseInt(&p);
        while (*p == ',') { p++; }
        c = ParseInt(&p);
        while (*p == ',') { p++; }
        e = ParseInt(&p);

        if ((a >= b) || (c >= e)) { Reply("ERR\n"); return; }
        if ((a < -(int32_t)LIM_FREE_10) || (b > (int32_t)LIM_FREE_10) ||
            (c < -(int32_t)LIM_FREE_10) || (e > (int32_t)LIM_FREE_10)) { Reply("ERR\n"); return; }

        s_xlo10 = a;
        s_xhi10 = b;
        s_ylo10 = c;
        s_yhi10 = e;
        Reply("OK\n");
        return;
    }
    if ((strcmp(line, "MD") == 0) || (strcmp(line, "md") == 0))
    {
        s_auto = 0u;
        /* 注意: MD 只切模式, 【不】使能转盘.
         * 按现场要求: 上电后转盘一直失能(手可转), 只有真正要转盘(RT/TS)时才使能,
         * 否则 App 一启动就发 MD, 转盘又会被锁住. */
        Reply("OK\n");
        return;
    }
    if ((strcmp(line, "AT") == 0) || (strcmp(line, "at") == 0))
    {
        s_auto = 1u;
        /* 按要求: 不失效能, 空闲也保持使能锁位(不刹车) */
        Reply("OK\n");
        return;
    }
    /* EN: 清 X/Y 刹车与故障; 不解除转盘刹车(防止上位机超时自动补 EN 导致转盘解刹自激) */
    if ((strcmp(line, "EN") == 0) || (strcmp(line, "en") == 0))
    {
        Pd42_NoData(USART2, ADDR_X,  0xFBu);
        Pd42_NoData(USART3, ADDR_Y,  0xFBu);
        s_estop = 0u;
        Reply("OK\n");
        return;
    }


    if ((strcmp(line, "ST") == 0) || (strcmp(line, "st") == 0))
    {
        StopAll();
        s_estop = 1u;
        Reply("OK\n");
        return;
    }
    if ((strcmp(line, "ZH") == 0) || (strcmp(line, "zh") == 0))
    {
        JogStop();
        s_x_cnt = 0;
        s_y_cnt = 0;
        s_slot = 0;
        s_tt_rem = 0;
        s_tt_abs = 0;
        s_tt_abs_synced = 1u;
        Pd42_NoData(USART2, ADDR_TT, 0xF8u);   /* 转盘绝对位置清零 */
        Pd42_NoData(USART2, ADDR_X, 0xF8u);      /* 驱动器位置清零 */
        Pd42_NoData(USART3, ADDR_Y, 0xF8u);
        Reply("OK\n");
        return;
    }
    /* GX,<x10>,<y10>: 走绝对坐标, 单位 0.1mm (视觉/上位机用). 例: GX,1250,830
     *   - 速度/加减速与手动点动完全相同
     *   - 软限位开启时超范围回 ERR, 不发起运动
     *   - 到点回 DONE; 结束后记账 = 目标(顺带校准漂移) */
    if (((line[0] == 'G') || (line[0] == 'g')) &&
        ((line[1] == 'X') || (line[1] == 'x')))
    {
        int32_t x10;
        int32_t y10;
        int32_t cx;
        int32_t cy;

        p = line + 2;
        while (*p == ',') { p++; }
        if (!(((*p >= 0x30) && (*p <= 0x39)) || (*p == 0x2D) || (*p == 0x2B))) { Reply("ERR\n"); return; }
        x10 = ParseInt(&p);
        while (*p == ',') { p++; }
        if (!(((*p >= 0x30) && (*p <= 0x39)) || (*p == 0x2D) || (*p == 0x2B))) { Reply("ERR\n"); return; }
        y10 = ParseInt(&p);

        cx = x10 * CNT_PER_MM10_X;
        cy = y10 * CNT_PER_MM10_Y;

        if ((cx < LimXLo()) || (cx > LimXHi()) ||
            (cy < LimYLo()) || (cy > LimYHi()))
        {
            Reply("ERR\n");
            return;
        }

        JogStop();
        GoAbsCnt(cx, cy);
        Reply("DONE\n");
        return;
    }

    /* GH: 回零点(绝对位置 0) */
    if ((strcmp(line, "GH") == 0) || (strcmp(line, "gh") == 0))
    {
        JogStop();
        GoAbsCnt(0, 0);
        Reply("DONE\n");
        return;
    }

    /* 运动类: 自动模式下一律拒绝 */
    if (s_auto != 0u)
    {
        Reply("ERR\n");
        return;
    }

    /* ===== 舵机: 纯脉宽桥 =====
     *   SP<ch>,<us>   设某一路脉宽(us); ch=1..3, us=0 表示关掉这一路脉冲
     *   SQ            查询三路当前实际脉宽
     *   SO            三路全部关脉冲
     *
     * 角度/速度/停止点/死区 的换算全在相机端(servo_remote App)里,
     * 这里只认"微秒", 所以以后调舵机参数不用再烧 STM32。
     * 注意: ST 是电机急停, 在本分支之前就已经处理掉了, 不会冲突 */
    /* IT: I2C 自检 —— 读 PCA9685 的 MODE1(0x00).
     * 正常应答: I2C,20 (唤醒+自动递增). 没应答说明 没接板/线错/没供电/地址不是0x40 */
    if ((strcmp(line, "IT") == 0) || (strcmp(line, "it") == 0))
    {
        uint8_t v = 0u;
        char    buf[10];
        uint8_t hi;
        uint8_t lo;

        if (Pca_Read(0x00u, &v) == 0u)
        {
            Reply("I2C,ERR\n");
            return;
        }

        hi = (uint8_t)((v >> 4) & 0x0Fu);
        lo = (uint8_t)(v & 0x0Fu);

        buf[0] = 'I'; buf[1] = '2'; buf[2] = 'C'; buf[3] = ',';
        buf[4] = (char)((hi < 10u) ? ('0' + hi) : ('A' + (hi - 10u)));
        buf[5] = (char)((lo < 10u) ? ('0' + lo) : ('A' + (lo - 10u)));
        buf[6] = '\n'; buf[7] = 0;
        Reply(buf);
        return;
    }

    /* PK,<千分比>: 脉宽比例校准. 默认 1067 (实测板子周期 18.75ms)
     *   调法: 发 SP1,1500, 若舵机仍慢慢转, 就往大/小调这个数, 直到完全停住 */
    /* 原固件这里用 strcmp(line,"PK"), 带参数的 "PK,1067" 永远对不上 -> 回 ERR; 改成前缀匹配 */
    if (((line[0] == 'P') || (line[0] == 'p')) && ((line[1] == 'K') || (line[1] == 'k')))
    {
        int32_t v;
        p = line + 2;
        while (*p == ',') { p++; }
        v = ParseInt(&p);
        if ((v < 500) || (v > 2000)) { Reply("ERR\n"); return; }
        s_pca_scale = (uint32_t)v;
        Pca_SetUs(0u, s_sv_cur[0]);
        Pca_SetUs(1u, s_sv_cur[1]);
        Pca_SetUs(2u, s_sv_cur[2]);
        Reply("OK\n");
        return;
    }

    /* PG: 回读板子状态 -> PCA,<MODE1 十六进制>,<预分频>,<比例> */
    if ((strcmp(line, "PG") == 0) || (strcmp(line, "pg") == 0))
    {
        uint8_t m1 = 0u;
        uint8_t ps = 0u;
        char    buf[24];
        uint8_t hi;
        uint8_t lo;
        uint8_t i2 = 0u;
        uint8_t k3;
        char    d3[5];

        if (Pca_Read(0x00u, &m1) == 0u) { Reply("PCA,ERR\n"); return; }
        Pca_Read(0xFEu, &ps);

        buf[i2++] = 'P'; buf[i2++] = 'C'; buf[i2++] = 'A'; buf[i2++] = ',';
        hi = (uint8_t)((m1 >> 4) & 0x0Fu);
        lo = (uint8_t)(m1 & 0x0Fu);
        buf[i2++] = (char)((hi < 10u) ? ('0' + hi) : ('A' + (hi - 10u)));
        buf[i2++] = (char)((lo < 10u) ? ('0' + lo) : ('A' + (lo - 10u)));
        buf[i2++] = ',';

        k3 = 0u;
        if (ps == 0u) { d3[k3++] = '0'; }
        while (ps > 0u) { d3[k3++] = (char)('0' + (ps % 10u)); ps = (uint8_t)(ps / 10u); }
        while (k3 > 0u) { buf[i2++] = d3[--k3]; }
        buf[i2++] = ',';

        k3 = 0u;
        {
            uint32_t sc = s_pca_scale;
            if (sc == 0u) { d3[k3++] = '0'; }
            while (sc > 0u) { d3[k3++] = (char)('0' + (sc % 10u)); sc /= 10u; }
            while (k3 > 0u) { buf[i2++] = d3[--k3]; }
        }
        buf[i2++] = '\n';
        buf[i2]   = 0;
        Reply(buf);
        return;
    }

    if ((line[0] == 'S') || (line[0] == 's'))
    {
        if ((line[1] == 'P') || (line[1] == 'p'))
        {
            uint8_t ch;
            int32_t us;

            if ((line[2] < '1') || (line[2] > '3')) { Reply("ERR\n"); return; }
            ch = (uint8_t)(line[2] - '1');

            p = line + 3;
            while (*p == ',') { p++; }
            us = ParseInt(&p);

            if (us < 0) { us = 0; }
            if ((us > 0) && (us < (int32_t)SV_MIN_US)) { us = (int32_t)SV_MIN_US; }
            if (us > (int32_t)SV_MAX_US) { us = (int32_t)SV_MAX_US; }

            Sv_Set(ch, (uint16_t)us);
            Reply("OK\n");
            return;
        }
        if ((line[1] == 'Q') || (line[1] == 'q'))
        {
            ReplySv();
            return;
        }
        if ((line[1] == 'O') || (line[1] == 'o'))
        {
            Sv_Set(0u, 0u);
            Sv_Set(1u, 0u);
            Sv_Set(2u, 0u);
            Reply("OK\n");
            return;
        }
        Reply("ERR\n");
        return;
    }


    /* 连动: JGX+ / JGX- / JGY+ / JGY- 开始(分段走, 每段 JOG_CHUNK_10); JGS 松手
     * 松手不刹车: 当前这段走完就停, 位置按实际发出的计数记账 */
    if (((line[0] == 'J') || (line[0] == 'j')) &&
        ((line[1] == 'G') || (line[1] == 'g')))
    {
        uint8_t  ax;
        int8_t   sgn;
        int32_t  c10;

        if ((line[2] == 'S') || (line[2] == 's'))
        {
            f1_jog_release(&s_jog);
            Reply("OK\n");
            return;
        }

        if ((line[2] == 'X') || (line[2] == 'x'))      { ax = 0u; c10 = CNT_PER_MM10_X; }
        else if ((line[2] == 'Y') || (line[2] == 'y')) { ax = 1u; c10 = CNT_PER_MM10_Y; }
        else                                           { Reply("ERR\n"); return; }

        if      (line[3] == '+') { sgn = 1; }
        else if (line[3] == '-') { sgn = -1; }
        else                     { Reply("ERR\n"); return; }

        /* 同方向还按着: 不重启(App 按住时会续发) */
        if ((s_jog.active != 0u) && (s_jog.axis == ax) && (s_jog.dir == sgn))
        {
            Reply("OK\n");
            return;
        }

        JogStop();

        if (!f1_jog_start(&s_jog, ax, sgn,
                          (ax == 0u) ? s_x_cnt : s_y_cnt,
                          (ax == 0u) ? LimXLo() : LimYLo(),
                          (ax == 0u) ? LimXHi() : LimYHi(),
                          JOG_CHUNK_10 * c10))
        {
            Reply("ERR\n");
            return;
        }

        JogTick();                 /* 立即发第一段 */
        Reply("OK\n");
        return;
    }
    if ((line[0] == 'J') || (line[0] == 'j'))
    {
        int32_t d;
        int32_t cx;
        int32_t cy;
        int32_t nx;
        int32_t ny;

        p = line + 2;
        d = ParseInt(&p);

        if ((line[1] == 'X') || (line[1] == 'x'))
        {
            cx = d * CNT_PER_MM10_X;
            nx = s_x_cnt + cx;
        if ((nx < LimXLo()) || (nx > LimXHi())) { Reply("ERR\n"); return; }
            JogStop();
            XY_MoveCnt(cx, 0);
            s_x_cnt = nx;
        }
        else if ((line[1] == 'Y') || (line[1] == 'y'))
        {
            cy = d * CNT_PER_MM10_Y;
            ny = s_y_cnt + cy;
        if ((ny < LimYLo()) || (ny > LimYHi())) { Reply("ERR\n"); return; }
            JogStop();
            XY_MoveCnt(0, cy);
            s_y_cnt = ny;
        }
        else
        {
            Reply("ERR\n");
            return;
        }
        Reply("DONE\n");
        return;
    }

    /* ===== 转台驱动器诊断/调参 (需 PA3 接驱动器 TX) ===== */
    /* QRI,<func>: 通用查询, 原样打印回包数据(十进制) -> QRI,<func>,<len>,<b0>,... */
    if (((line[0] == 'Q') || (line[0] == 'q')) &&
        ((line[1] == 'R') || (line[1] == 'r')) &&
        ((line[2] == 'I') || (line[2] == 'i')))
    {
        uint8_t  code;
        uint8_t  d0[1];
        uint8_t  rb[20];
        uint8_t  cnt;
        char     ob[96];
        uint8_t  k;
        uint8_t  i;

        p = line + 3;
        while (*p == ',') { p++; }
        code = (uint8_t)ParseInt(&p);

        d0[0] = 0u;
        cnt = Tt_Query(code, d0, 0u, rb, 20u);
        if (cnt == 0u) { Reply("ERR\n"); return; }
        if (rb[0] != 0x01u) { Reply("ERR\n"); return; }      /* 结果码非成功 */

        ob[0] = 'Q'; ob[1] = 'R'; ob[2] = 'I'; ob[3] = ',';
        k = PutInt(ob, 4u, (int32_t)code);
        ob[k] = ','; k++;
        k = PutInt(ob, k, (int32_t)cnt);
        for (i = 0u; i < cnt; i++)
        {
            ob[k] = ','; k++;
            k = PutInt(ob, k, (int32_t)rb[i]);
        }
        ob[k] = '\n'; k++; ob[k] = 0;
        Reply(ob);
        return;
    }

    /* QPID: 读位置环 PID (0x27) -> PID,<P>,<I>,<D> */
    if (((line[0] == 'Q') || (line[0] == 'q')) &&
        ((line[1] == 'P') || (line[1] == 'p')) &&
        ((line[2] == 'I') || (line[2] == 'i')) &&
        ((line[3] == 'D') || (line[3] == 'd')))
    {
        uint8_t  d0[1];
        uint8_t  q[16];
        uint8_t  cnt;
        char     ob[64];
        uint8_t  k;
        uint32_t kp;
        uint32_t ki;
        uint32_t kd;

        d0[0] = 0u;
        cnt = Tt_Query(0x27u, d0, 0u, q, 16u);
        if (cnt < 13u) { Reply("ERR\n"); return; }
        if (q[0] != 0x01u) { Reply("ERR\n"); return; }

        kp = ((uint32_t)q[1] << 24) | ((uint32_t)q[2] << 16) | ((uint32_t)q[3] << 8) | (uint32_t)q[4];
        ki = ((uint32_t)q[5] << 24) | ((uint32_t)q[6] << 16) | ((uint32_t)q[7] << 8) | (uint32_t)q[8];
        kd = ((uint32_t)q[9] << 24) | ((uint32_t)q[10] << 16) | ((uint32_t)q[11] << 8) | (uint32_t)q[12];

        ob[0] = 'P'; ob[1] = 'I'; ob[2] = 'D'; ob[3] = ',';
        k = PutInt(ob, 4u, (int32_t)kp);
        ob[k] = ','; k++;
        k = PutInt(ob, k, (int32_t)ki);
        ob[k] = ','; k++;
        k = PutInt(ob, k, (int32_t)kd);
        ob[k] = '\n'; k++; ob[k] = 0;
        Reply(ob);
        return;
    }

    /* TPID,<P>,<I>,<D>: 写位置环 PID (0x63) — 只改内存, 断电恢复; 永久保存发 PSAVE */
    if (((line[0] == 'T') || (line[0] == 't')) &&
        ((line[1] == 'P') || (line[1] == 'p')) &&
        ((line[2] == 'I') || (line[2] == 'i')) &&
        ((line[3] == 'D') || (line[3] == 'd')))
    {
        int32_t kp;
        int32_t ki;
        int32_t kd;

        p = line + 4;
        if (*p != ',') { Reply("ERR\n"); return; }
        p++;
        kp = ParseInt(&p);
        if (*p != ',') { Reply("ERR\n"); return; }
        p++;
        ki = ParseInt(&p);
        if (*p != ',') { Reply("ERR\n"); return; }
        p++;
        kd = ParseInt(&p);

        if ((kp < 0) || (kp > 100000) || (ki < 0) || (ki > 100000) ||
            (kd < 0) || (kd > 100000))
        {
            Reply("ERR\n");
            return;
        }

        Pd42_WritePid(USART2, ADDR_TT, (uint32_t)kp, (uint32_t)ki, (uint32_t)kd);
        s_tt_pid_applied = 1u;
        Reply("OK\n");
        return;
    }

    /* PSAVE: 参数保存 (0x04) — 把当前 PID 等写进驱动器 EEPROM */
    if ((strcmp(line, "PSAVE") == 0) || (strcmp(line, "psave") == 0))
    {
        uint8_t d0[1];
        uint8_t q[4];

        d0[0] = 0u;
        if (Tt_Query(0x04u, d0, 0u, q, 4u) == 0u) { Reply("ERR\n"); return; }
        if (q[0] != 0x01u) { Reply("ERR\n"); return; }
        Reply("OK\n");
        return;
    }

    /* TMODE,<0|1|2> / TMODE?: 0=闭环相对(0xF3) 1=开环相对(0xE2) 2=闭环绝对(0xF2,单向正转零累积误差) */
    if ((strcmp(line, "TMODE?") == 0) || (strcmp(line, "tmode?") == 0))
    {
        char ob[12];
        ob[0] = 'T'; ob[1] = 'M'; ob[2] = 'O'; ob[3] = 'D'; ob[4] = 'E'; ob[5] = ',';
        ob[6] = (char)('0' + s_tt_mode);
        ob[7] = '\n'; ob[8] = 0;
        Reply(ob);
        return;
    }
    if ((strcmp(line, "TMODE,0") == 0) || (strcmp(line, "tmode,0") == 0))
    {
        s_tt_mode = 0u;
        s_tt_abs_synced = 0u;
        Reply("OK\n");
        return;
    }
    if ((strcmp(line, "TMODE,1") == 0) || (strcmp(line, "tmode,1") == 0))
    {
        s_tt_mode = 1u;
        s_tt_abs_synced = 0u;
        Reply("OK\n");
        return;
    }
    if ((strcmp(line, "TMODE,2") == 0) || (strcmp(line, "tmode,2") == 0))
    {
#if (TURNTABLE_PULSE == 0)
#if (TT_BRAKE_NOW == 1)
        if (s_tt_braked != 0u)
        {
            Pd42_NoData(USART2, ADDR_TT, 0xFBu);
            s_tt_braked = 0u;
            DelayMs(10u);
        }
#endif
        Pd42_NoData(USART2, ADDR_TT, 0xF8u);   /* 切入绝对模式先同步清零驱动器位置, 防止跳变跑飞 */
        DelayMs(10u);
#endif
        s_tt_abs  = 0;
        s_tt_rem  = 0;
        s_tt_abs_synced = 1u;
        s_tt_mode = 2u;
        Reply("OK\n");
        return;
    }

    /* TSTP: 立刻给转盘驱动器发 0xFC(刹车), 用于现场确认屏幕是否显示"刹车" */
    if ((strcmp(line, "TSTP") == 0) || (strcmp(line, "tstp") == 0))
    {
        Pd42_NoData(USART2, ADDR_TT, 0xFCu);
#if (TT_BRAKE_NOW == 1)
        s_tt_braked = 1u;
#endif
        Reply("OK\n");
        return;
    }
    /* TCLR: 发 0xFB 清除状态(刹车/堵转/失能) */
    if ((strcmp(line, "TCLR") == 0) || (strcmp(line, "tclr") == 0))
    {
        Pd42_NoData(USART2, ADDR_TT, 0xFBu);
#if (TT_BRAKE_NOW == 1)
        s_tt_braked = 0u;
#endif
        Reply("OK\n");
        return;
    }

    /* TB,<0|1>,<delay_ms> / TB?: 运行时设/查转盘到位自动刹车开关与刹车前等待时间(0~2000ms) */
    if (((line[0] == 'T') || (line[0] == 't')) &&
        ((line[1] == 'B') || (line[1] == 'b')))
    {
#if (TT_BRAKE_NOW == 1)
        int32_t en;
        int32_t dms;
        char    ob[24];
        uint8_t k;

        if (line[2] == '?')
        {
            ob[0] = 'T'; ob[1] = 'B'; ob[2] = ',';
            k = PutInt(ob, 3u, (int32_t)s_tt_brake_en);
            ob[k] = ','; k++;
            k = PutInt(ob, k, (int32_t)s_tt_brake_ms);
            ob[k] = '\n'; k++; ob[k] = 0;
            Reply(ob);
            return;
        }
        p = line + 2;
        if (*p != ',') { Reply("ERR\n"); return; }
        p++;
        if (!((*p >= '0') && (*p <= '9'))) { Reply("ERR\n"); return; }
        en = ParseInt(&p);
        if (*p != ',') { Reply("ERR\n"); return; }
        p++;
        if (!((*p >= '0') && (*p <= '9'))) { Reply("ERR\n"); return; }
        dms = ParseInt(&p);
        if ((*p != '\0') || ((en != 0) && (en != 1)) || (dms < 0) || (dms > 2000))
        {
            Reply("ERR\n");
            return;
        }
        s_tt_brake_en = (uint8_t)en;
        s_tt_brake_ms = (uint32_t)dms;
        Reply("OK\n");
        return;
#else
        Reply("ERR\n");
        return;
#endif
    }

    /* TP,<rpm>,<accel>: 设转盘巡航速度/加减速档 (运行时可调, 不保存)

     * TG,<fin_cnt>,<fin_rpm>: 设两段式的"最后一段距离"和"慢速" (fin_cnt=0 表示不分段) */
    if (((line[0] == 'T') || (line[0] == 't')) &&
        ((line[1] == 'P') || (line[1] == 'p')))
    {
        int32_t a;
        int32_t b;

        p = line + 2;
        while (*p == ',') { p++; }
        a = ParseInt(&p);
        while (*p == ',') { p++; }
        b = ParseInt(&p);

        if ((a < 1) || (a > 200) || (b < 1) || (b > 255)) { Reply("ERR\n"); return; }

        s_tt_rpm = (uint32_t)a;
        s_tt_acc = (uint32_t)b;
        Reply("OK\n");
        return;
    }

    if (((line[0] == 'T') || (line[0] == 't')) &&
        ((line[1] == 'G') || (line[1] == 'g')))
    {
        int32_t a;
        int32_t b;

        p = line + 2;
        while (*p == ',') { p++; }
        a = ParseInt(&p);
        while (*p == ',') { p++; }
        b = ParseInt(&p);

        if ((a < 0) || (a > 8000) || (b < 1) || (b > 100)) { Reply("ERR\n"); return; }

        s_tt_fin_cnt = a;
        s_tt_fin_rpm = (uint32_t)b;
        Reply("OK\n");
        return;
    }

    if (((line[0] == 'R') || (line[0] == 'r')) &&
        ((line[1] == 'T') || (line[1] == 't')))
    {
        int32_t d;

        p = line + 2;
        if (!(((*p >= '0') && (*p <= '9')) || (*p == '+') || (*p == '-'))) { Reply("ERR\n"); return; }
        d = ParseInt(&p);
        if ((*p != '\0') || (d == 0) || (d < -5) || (d > 5)) { Reply("ERR\n"); return; }

        TT_MoveSlots(d);
        Reply("DONE\n");
        return;
    }

    if (((line[0] == 'T') || (line[0] == 't')) &&
        ((line[1] == 'S') || (line[1] == 's')))
    {
        int32_t slot;

        p = line + 2;
        if (!((*p >= '0') && (*p <= '9'))) { Reply("ERR\n"); return; }
        slot = ParseInt(&p);
        if ((*p != '\0') || (slot < 0) || (slot > 5)) { Reply("ERR\n"); return; }

        TT_GotoSlot(slot);
        Reply("DONE\n");
        return;
    }

    Reply("ERR\n");
}

/* ============================== 8. main ============================== */

int main(void)
{
    char        line[64];
    uint8_t     len = 0u;
    uint8_t     bad = 0u;          /* 本行超长或含 NUL: 一定不是合法指令 */
    int16_t     c;
    uint32_t    last_cmd;
    uint8_t     i;
    F1QuietGate gate;
#if (TT_PID_AUTOSOFT == 1)
    uint32_t    s_pid_t = 0u;
    uint8_t     s_pid_done = 0u;
#endif

    Tick_Init();
    Led_Init();
    Uart_InitAll();
    Servo_Init();
#if (TURNTABLE_PULSE == 1)
    TT_Init();
#endif
    f1_jog_init(&s_jog);
    f1_gate_init(&gate);

    /* 上电不给驱动器发任何帧!
     * 原因(实测): 帧发早了会被驱动器的自检丢掉 -> 停在"刹车"; 发晚了(等 600ms 后连发)
     * 反而会让它跳到"异常". 所以干脆不碰: 它自己怎么初始化就怎么显示,
     * 第一条运动指令(0xF3/0xF2)会自动解刹并使能 —— 这是已验证的行为. */

    /* 开机闪 3 下 */
    for (i = 0u; i < 3u; i++)
    {
        Led_On();  DelayMs(120u);
        Led_Off(); DelayMs(120u);
    }

    /* 2026-11-29 改: 上电不再发 READY, 串口保持静默.
     * USART1 同时是 MaixCAM 的 U-Boot/内核控制台: STM32 先上电时, 任何回包都可能打断 U-Boot 自动启动.
     * 收到第一条合法指令(如心跳 "?")才开始回包; 3 秒没有合法指令就重新静默(MaixCAM 可能重启了).
     * 静默期间的非法行(开机日志)直接丢弃, 既不执行也不回 ERR. */

    last_cmd = s_ms;

    while (1)
    {
#if (TT_PID_AUTOSOFT == 1)
        /* 开机 1.5s(驱动器自检完): 读 PID -> 打印 -> 各减半写回(不保存) */
        if (s_pid_done == 0u)
        {
            if (s_pid_t == 0u) { s_pid_t = 1500u; }
            if ((int32_t)(s_ms - s_pid_t) >= 0)
            {
                uint8_t q[16];
                uint8_t d0[1];
                uint8_t cnt;
                uint32_t pp;
                uint32_t ii;
                uint32_t dd;
                char    ob[64];
                uint8_t k;

                /* 先打开驱动器"指令回响"(0x6F, 1 字节 1=回响), 否则一切查询都收不到回包 */
                d0[0] = 1u;
                Pd42_Frame(USART2, ADDR_TT, 0x6Fu, d0, 1u);
                DelayMs(30u);


                d0[0] = 0u;
                cnt = Tt_Query(0x27u, d0, 0u, q, 16u);
                s_pid_done = 1u;

                if ((cnt >= 13u) && (q[0] == 0x01u))
                {
                    pp = ((uint32_t)q[1] << 24) | ((uint32_t)q[2] << 16) | ((uint32_t)q[3] << 8) | (uint32_t)q[4];
                    ii = ((uint32_t)q[5] << 24) | ((uint32_t)q[6] << 16) | ((uint32_t)q[7] << 8) | (uint32_t)q[8];
                    dd = ((uint32_t)q[9] << 24) | ((uint32_t)q[10] << 16) | ((uint32_t)q[11] << 8) | (uint32_t)q[12];

                    ob[0] = 'P'; ob[1] = 'I'; ob[2] = 'D'; ob[3] = ',';
                    k = PutInt(ob, 4u, (int32_t)pp);
                    ob[k] = ','; k++; k = PutInt(ob, k, (int32_t)ii);
                    ob[k] = ','; k++; k = PutInt(ob, k, (int32_t)dd);
                    ob[k] = '\n'; k++; ob[k] = 0;
                    Reply(ob);

                    Pd42_WritePid(USART2, ADDR_TT,
                                  (pp * TT_PID_SOFT_NUM) / TT_PID_SOFT_DEN,
                                  (ii * TT_PID_SOFT_NUM) / TT_PID_SOFT_DEN,
                                  (dd * TT_PID_SOFT_NUM) / TT_PID_SOFT_DEN);

                    ob[0] = 'N'; ob[1] = 'E'; ob[2] = 'W'; ob[3] = ',';
                    k = PutInt(ob, 4u, (int32_t)((pp * TT_PID_SOFT_NUM) / TT_PID_SOFT_DEN));
                    ob[k] = ','; k++; k = PutInt(ob, k, (int32_t)((ii * TT_PID_SOFT_NUM) / TT_PID_SOFT_DEN));
                    ob[k] = ','; k++; k = PutInt(ob, k, (int32_t)((dd * TT_PID_SOFT_NUM) / TT_PID_SOFT_DEN));
                    ob[k] = '\n'; k++; ob[k] = 0;
                    Reply(ob);
                }
                else
                {
                    Reply("PIDERR\n");     /* PA3 没接好 / 驱动器不应答 */
#if (TT_PID_BLIND == 1)
                    /* 读不到就盲写一组更软的值(不保存), 直接验证"增益过高"这个假设 */
                    Pd42_WritePid(USART2, ADDR_TT,
                                  (uint32_t)TT_PID_BLIND_P,
                                  (uint32_t)TT_PID_BLIND_I,
                                  (uint32_t)TT_PID_BLIND_D);
                    Reply("PIDBLIND\n");
#endif
                }
            }
        }
#endif

        c = Rx_Get();

        if (c >= 0)
        {
            if ((c == '\n') || (c == '\r'))
            {
                if ((len > 0u) || (bad != 0u))
                {
                    line[len] = 0;
                    if (bad != 0u)
                    {
                        if (gate.quiet == 0u) { Reply("ERR\n"); }
                    }
                    else if (f1_gate_line(&gate, line, s_ms) == F1_LINE_HANDLE)
                    {
                        Handle(line);
                        last_cmd = s_ms;
                        s_ever_cmd = 1u;
                        s_link_lost = 0u;
                    }
                    len = 0u;
                    bad = 0u;
                }
            }
            else if (c == 0)
            {
                bad = 1u;
            }
            else if (len < (uint8_t)(sizeof(line) - 1u))
            {
                line[len++] = (char)c;
            }
            else
            {
                bad = 1u;
            }
            continue;
        }

        /* 手动模式下 3 秒没有指令 -> 停机保护(沿用原固件; 连动先走完当前段再停) */
        if ((s_ever_cmd != 0u) &&
            f1_link_should_stop(s_auto, s_estop, s_link_lost, s_ms, last_cmd))
        {
            /* 只停"连动"(Jog), 不再给 X/Y/转盘 发 0xFC:
             * 否则每转完一格静默 3 秒, X 轴就被刹一次(现场反馈: 转盘刹车把 X 也刹了). */
            JogStop();
            s_link_lost = 1u;      /* 只标记链路丢失, 下一条指令自动恢复 */
        }

        f1_gate_tick(&gate, s_ms);
        JogTick();                 /* 连动: 上一段走完就记账并发下一段 */

        DelayMs(1u);
    }
}
