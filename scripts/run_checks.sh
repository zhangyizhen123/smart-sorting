#!/usr/bin/env bash
# 智能分拣项目：交付前自检（Linux / WSL / macOS）
#   bash scripts/run_checks.sh
# Python 单元测试、STM32 主机测试（三组 + f103_remote 逻辑 + 整机仿真）、任务表一致性检查。
set -u
cd "$(dirname "$0")/.."
PY=.venv-vision/bin/python
[ -x "$PY" ] || PY="${PYTHON:-python3}"
out="$(mktemp -d)"
declare -a names=() res=()
run() { local n="$1"; shift; echo; echo "==== $n ===="; if "$@"; then res+=("通过"); else res+=("失败"); fi; names+=("$n"); }
CF="-std=c11 -Wall -Wextra -Werror -pedantic"

run "Python 单元测试" "$PY" -m unittest discover -s vision/tests -p "test_*.py"
if command -v gcc >/dev/null 2>&1; then
  run "STM32 protocol"   bash -c "gcc $CF -Ifirmware/stm32 firmware/stm32/test_sorting_protocol.c -o $out/p && $out/p"
  run "STM32 controller" bash -c "gcc $CF -Ifirmware/stm32 firmware/stm32/sorting_controller.c firmware/stm32/test_sorting_controller.c -o $out/c && $out/c"
  run "STM32 stream"     bash -c "gcc $CF -Ifirmware/stm32 firmware/stm32/sorting_stream.c firmware/stm32/sorting_controller.c firmware/stm32/test_sorting_stream.c -o $out/s && $out/s"
  run "f103_remote 逻辑" bash -c "gcc $CF -Ifirmware/f103_remote firmware/f103_remote/f103_logic.c firmware/f103_remote/test_f103_logic.c -o $out/f && $out/f"
  run "f103_remote 仿真" bash -c "gcc -std=gnu11 -O1 -pthread -Wall -Wextra -Wno-sign-compare -Werror -Ifirmware/f103_remote/host_sim -Ifirmware/f103_remote -Dmain=fw_main firmware/f103_remote/host_sim/sim_f103.c firmware/f103_remote/f103_logic.c -o $out/sim && $out/sim"
else
  names+=("STM32 主机测试"); res+=("未跑（没装 gcc）")
fi
run "任务表一致性" "$PY" scripts/update_task_tracker.py check

echo; echo "==== 汇总 ===="
bad=0
for i in "${!names[@]}"; do printf '%-20s %s\n' "${names[$i]}" "${res[$i]}"; [ "${res[$i]}" = "失败" ] && bad=1; done
exit $bad
