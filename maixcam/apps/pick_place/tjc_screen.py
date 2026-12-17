"""淘晶驰（TJC / USART HMI）串口屏驱动，MaixCAM 2 侧。

接线与屏幕工程见 docs/串口屏方案.md。屏幕工程里 main 页约定的控件：
  n0 数值（序号）、t0 文本（物品名称）、p0 图片（资源 ID 见 display_map.pic_id）、n1 数值（成功总数）。

``dev`` 只需 ``write(bytes)`` 和 ``read(n) -> bytes``（maix uart.UART 或 pyserial 皆可，
板上用法见 open_maix_uart）；时钟与睡眠可注入，便于电脑上单测。
"""

import time

from display_map import BLANK_PIC_ID, item_name, pic_id, safe_item_name, safe_pic_id

TERM = b"\xff\xff\xff"
# MaixCAM 2 UART4：A21=TX、A22=RX。屏出厂波特率 9600（2026-12-05 实测 TJC4827T150_011N 只在 9600 应答），
# 工程里不要改 bauds，保持 9600；发一次约 60 字节 ≈ 70 ms，够用。
SCREEN_UART = ("/dev/ttyS4", 9600)
N_BINS = 6
GRID_BCO_NORMAL = 8519
GRID_BCO_ACTIVE = 4710
SCREEN_BG_DARK = 6406
SCREEN_FG_WHITE = 65535


def open_maix_uart():
    """板上打开 UART4（A21/A22）。ttyS0 留给 STM32，不要动。"""
    from maix import uart, pinmap, err
    try:  # 本进程不再自己监听默认通信协议（comm.set_comm_method 在这版 maix 里不存在）
        from maix import comm
        comm.rm_default_comm_listener()
    except Exception:
        pass
    err.check_raise(pinmap.set_pin_function("A21", "UART4_TX"), "A21")
    err.check_raise(pinmap.set_pin_function("A22", "UART4_RX"), "A22")
    return uart.UART(SCREEN_UART[0], SCREEN_UART[1])


class TjcScreen:
    def __init__(self, dev, clock_ms=None, sleep_ms=None, blind=False):
        """blind=True：板上 launcher 守护进程还在读 ttyS4、吞掉屏的应答时用——
        不等应答，按 9600 波特率的发送时间加余量等待后当作已显示（2026-12-05 实测，见 docs/串口屏方案.md 第 8 节）。"""
        self.blind = blind
        self.dev = dev
        self.clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self.sleep_ms = sleep_ms or (lambda ms: time.sleep(ms / 1000.0))
        self.buf = b""

    def send(self, cmd):
        """发一条屏指令（GBK 编码 + 三个 0xFF）。"""
        self.dev.write(cmd.encode("gbk", "replace") + TERM)

    def _drain(self):
        data = self.dev.read(64)
        if data:
            self.buf += data

    def wait_ack(self, timeout_ms=300):
        """发 sendme 并等 0x66 应答。屏按顺序处理指令，收到应答说明前面的显示指令都执行完。"""
        self.buf = b""
        self._drain()
        self.buf = b""
        self.send("sendme")
        end = self.clock_ms() + timeout_ms
        while True:
            self._drain()
            if b"\x66" in self.buf and TERM in self.buf[self.buf.index(b"\x66"):]:
                return True
            if self.clock_ms() >= end:
                return False
            self.sleep_ms(5)

    def show_item(self, seq, shape, color, total, confirm=True, timeout_ms=300):
        """一件放进盒子后调用：序号、名称、图片、分拣成功总数。

        返回 True 表示屏幕已应答（或 confirm=False 只管发出）；False 表示屏没回应，
        调用方应重试或记日志，不能当成已显示。
        """
        self.send("n0.val=%d" % int(seq))
        self.send('t0.txt="%s"' % item_name(shape, color))
        self.send("p0.pic=%d" % pic_id(shape, color))
        self.send("n1.val=%d" % int(total))
        if self.blind:
            self.sleep_ms(150)       # 约 60 字节 @9600 ≈ 70 ms，屏处理 + 余量
            return True
        return self.wait_ack(timeout_ms) if confirm else True

    def show_done(self, text="分拣结束", confirm=True, timeout_ms=300):
        """分拣任务结束后仅更新顶栏文本。"""
        self.send('t0.txt="%s"' % str(text).replace('"', "'"))
        if self.blind:
            self.sleep_ms(100)
            return True
        return self.wait_ack(timeout_ms) if confirm else True

    def reset(self, total=0):
        """每轮开始：清空显示。pic 用 255 之类越界值不可靠，这里让工程里 p0 回到默认空白图 ID=16。"""
        self.send("n0.val=0")
        self.send('t0.txt=""')
        self.send("p0.pic=16")
        self.send("n1.val=%d" % int(total))
        if self.blind:
            self.sleep_ms(150)
            return True
        return self.wait_ack()


class TjcGridScreen(TjcScreen):
    """2 列 x 3 行六格表格版串口屏驱动。

    main 页控件约定：
      顶栏: n0 数值(最新序号)、t0 文本(最新物品名称)、n1 数值(分拣成功总数)
      六格(k=1..6): p{k} 图片(小图/空白16)、t{k} 文本(名称)、c{k} 文本(件数)
    """

    def __init__(self, dev, clock_ms=None, sleep_ms=None, blind=False):
        super().__init__(dev, clock_ms=clock_ms, sleep_ms=sleep_ms, blind=blind)
        self.active_bin = None

    def _finish(self, blind_ms, confirm=True, timeout_ms=400):
        if self.blind:
            self.sleep_ms(blind_ms)
            return True
        return self.wait_ack(timeout_ms) if confirm else True

    def reset(self, total=0, confirm=True, timeout_ms=800, redraw=False):
        """每轮开始清零顶栏并清空 1~6 号格。redraw=True 时先重载第 0 页恢复底图。"""
        if redraw:
            self.send("page 0")
            if self.blind:
                self.sleep_ms(100)
        self.send("n0.val=0")
        self.send('t0.txt=""')
        self.send("n1.val=%d" % int(total))
        for k in range(1, N_BINS + 1):
            self.send("p%d.pic=%d" % (k, BLANK_PIC_ID))
            self.send('t%d.txt=""' % k)
            self.send('c%d.txt=""' % k)
            self.send("t%d.bco=%d" % (k, GRID_BCO_NORMAL))
            self.send("c%d.bco=%d" % (k, GRID_BCO_NORMAL))
        self.active_bin = None
        return self._finish(550, confirm=confirm, timeout_ms=timeout_ms)

    def show_waiting(self, text="等待分拣开始", confirm=True, timeout_ms=400):
        """清屏并居中显示开机等待提示，不依赖额外的 .tft 页面。"""
        msg = str(text).replace('"', "'")
        self.send("cls %d" % SCREEN_BG_DARK)
        self.send(
            'xstr 0,106,480,60,0,%d,%d,1,1,1,"%s"'
            % (SCREEN_FG_WHITE, SCREEN_BG_DARK, msg)
        )
        return self._finish(150, confirm=confirm, timeout_ms=timeout_ms)

    def show_done(self, text="分拣结束", confirm=True, timeout_ms=300):
        """分拣任务结束后仅更新顶栏提示文本，保留序号、总数及六个盒子显示不变。"""
        self.send('t0.txt="%s"' % str(text).replace('"', "'"))
        return self._finish(100, confirm=confirm, timeout_ms=timeout_ms)

    def show_top(self, seq, shape, color, total, confirm=True, timeout_ms=300):
        """仅更新顶栏（用于手动 SLOT 0..5 或无盒号场景）。"""
        name = safe_item_name(shape, color).replace('"', "'")
        self.send("n0.val=%d" % int(seq))
        self.send('t0.txt="%s"' % name)
        self.send("n1.val=%d" % int(total))
        return self._finish(120, confirm=confirm, timeout_ms=timeout_ms)

    def show_bin(self, seq, bin_no, shape, color, count, total, capacity=4, confirm=True, timeout_ms=400):
        """投放一件进 bin_no(1..6) 后更新顶栏、对应格与高亮框。"""
        k = int(bin_no)
        if not 1 <= k <= N_BINS:
            raise ValueError("bin_no must be 1..%d, got %r" % (N_BINS, bin_no))
        cnt = int(count)
        cap = int(capacity)
        name = safe_item_name(shape, color).replace('"', "'")
        pid = safe_pic_id(shape, color)
        cnt_txt = ("%d/%d 满" % (cnt, cap)) if cnt >= cap else ("%d/%d 件" % (cnt, cap))
        self.send("n0.val=%d" % int(seq))
        self.send('t0.txt="%s"' % name)
        self.send("n1.val=%d" % int(total))
        self.send("p%d.pic=%d" % (k, pid))
        self.send('t%d.txt="%s"' % (k, name))
        self.send('c%d.txt="%s"' % (k, cnt_txt))
        if self.active_bin is not None and self.active_bin != k:
            self.send("t%d.bco=%d" % (self.active_bin, GRID_BCO_NORMAL))
            self.send("c%d.bco=%d" % (self.active_bin, GRID_BCO_NORMAL))
        if self.active_bin != k:
            self.send("t%d.bco=%d" % (k, GRID_BCO_ACTIVE))
            self.send("c%d.bco=%d" % (k, GRID_BCO_ACTIVE))
            self.active_bin = k
        return self._finish(250, confirm=confirm, timeout_ms=timeout_ms)
