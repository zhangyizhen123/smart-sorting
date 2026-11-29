"""从 SolidWorks 2015+ 的 .SLDPRT/.SLDASM 中取出内嵌的预览 PNG（不需要 SolidWorks）。

新版 SolidWorks 文件由若干段 raw-deflate 压缩数据组成，每段以 14 00 06 00 08 00 开头。
本脚本逐段尝试解压，找到 PNG 签名后写出。只读源文件，不修改 CAD。

用法：python scripts/sw_preview_extract.py <文件.SLDASM> [输出.png]
"""
import re
import sys
import zlib

MAGIC = b"\x14\x00\x06\x00\x08\x00"


def sections(data):
    for m in re.finditer(re.escape(MAGIC), data):
        p = m.start()
        for off in range(26, 400):
            try:
                o = zlib.decompressobj(-15)
                out = o.decompress(data[p + off:p + off + 5_000_000])
            except zlib.error:
                continue
            if len(out) > 32 and o.eof:
                yield out
                break


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else src.rsplit(".", 1)[0] + "_preview.png"
    data = open(src, "rb").read()
    for sec in sections(data):
        i = sec.find(b"\x89PNG")
        if i >= 0:
            open(dst, "wb").write(sec[i:])
            print(f"已写出 {dst}（{len(sec) - i} 字节）")
            return
    sys.exit("没有找到内嵌预览 PNG")


if __name__ == "__main__":
    main()
