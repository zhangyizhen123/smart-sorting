"""淘晶驰（TJC / USART HMI）串口屏驱动，MaixCAM 2 侧。

接线与屏幕工程见 docs/串口屏方案.md。屏幕工程里 main 页约定的控件：
  n0 数值（序号）、t0 文本（物品名称）、p0 图片（资源 ID 见 display_map.pic_id）、n1 数值（成功总数）。

``dev`` 只需 ``write(bytes)`` 和 ``read(n) -> bytes``（maix uart.UART 或 pyserial 皆可，
板上用法见 open_maix_uart）；时钟与睡眠可注入，便于电脑上单测。
"""

import time

from display_map import item_name, pic_id

TERM = b"\xff\xff\xff"
# MaixCAM 2 UART4：A21=TX、A22=RX。屏出厂波特率 9600（2026-12-05 实测 TJC4827T150_011N 只在 9600 应答），
# 工程里不要改 bauds，保持 9600；发一次约 60 字节 ≈ 70 ms，够用。
SCREEN_UART = ("/dev/ttyS4", 9600)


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
        self.dev.write(cmd.encode("gbk") + TERM)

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
