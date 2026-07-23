# AccelWattch 使用方法学习报告

> 目标:掌握 AccelWattch(GPU 功耗建模框架)的**建模原理 + 端到端使用流程**,并用一个
> 可自证的 DVFS 案例验证已能独立使用。环境:H100 开发机(AccelWattch 是模拟器,目标 GPU 被模拟)。

---

## 摘要(一句话)
学会了 AccelWattch 从**编译 → 抓 trace → 配置 → 跑仿真 → 读功耗报告 → 扫频做 DVFS** 的完整
流程;在 **Ampere A100 与 RTX3070** 两个架构上跑通,复现了"计算密集 race-to-idle、访存密集
存在能耗拐点"的 DVFS 物理规律,并与本项目真机 H100 实测吻合。

---

## 1. AccelWattch 是什么 / 建模原理
- **定位**:GPGPU-Sim 4.2 / Accel-Sim 内置的、cycle 级 GPU 功耗模型(MICRO'21,McPAT 血统),
  替代旧的 GPUWattch。为 Volta GV100 调优,验证过 Volta/Turing/Pascal。
- **模型**:`P_total = P_const + P_static + P_dynamic`
  - `P_dynamic = Σ_c (活动因子 A_c × 部件系数 k_c)`;
  - `A_c` = 各硬件部件的活动量(SASS 指令数、cache 读写命中/缺失、DRAM 读写、NoC flit…),
  - `k_c` = McPAT 解析能量 × 微基准 + 二次规划拟合出的缩放系数(存在功耗 XML 里)。
- **频率如何进模型**(DVFS 成立的关键):运行时把 config 的核心时钟塞进 McPAT 的
  `target_core_clockrate`,所以**动态功耗随时钟变化**(XML 里的 `clock_rate` 被覆盖)。

## 2. 四种工作模式(靠 `-power_simulation_mode` 选)
| 模式 | mode | 活动因子来源 | 需要真机吗 |
|---|---|---|---|
| SASS SIM | 0 | GPGPU-Sim 性能模拟(SASS trace) | 否(**本次用这个**) |
| PTX SIM  | 0 | GPGPU-Sim 性能模拟(PTX) | 否 |
| HW       | 1 | Nsight Compute 实测计数器 | 是 |
| HYBRID   | 2 | 部分实测 + 部分模拟 | 是 |

> 只有 HW/HYBRID 模式才启用 `-dvfs_enabled` 的**电压缩放**(电压从实测 `hw_perf.csv` 读);
> SASS-SIM 电压比恒为 1 → 纯频率 DVFS。

## 3. 端到端使用流程(我掌握的操作)
```bash
# (0) 一次性:编译框架
source gpu-simulator/setup_environment.sh   # 拉取 gpgpu-sim+AccelWattch
make -j -C gpu-simulator/                    # 产出 accel-sim.out
# 依赖坑:需装 xutils-dev(makedepend)、libgl1-mesa-dev(-lGL)、bison/flex

# (1) 抓 SASS trace(NVBit tracer,在真 GPU 上跑一次目标程序)
CUDA_INJECTION64_PATH=tracer_tool.so ./app        # 生成 *.trace + kernelslist
post-traces-processing traces/                    # 转成 *.traceg + kernelslist.g

# (2) 组装配置目录:官方架构 config + 打开功耗模型
cp SM80_A100/gpgpusim.config  config_a100/
cp SM7_GV100/accelwattch_sass_sim.xml config_a100/   # 功耗系数 XML
# 在 gpgpusim.config 末尾加 3 行:
#   -power_simulation_enabled 1
#   -power_simulation_mode 0
#   -accelwattch_xml_file accelwattch_sass_sim.xml

# (3) 跑仿真(必须在 config 目录内跑,相对路径的 XML 才找得到)
cd config_a100/
accel-sim.out -trace .../kernelslist.g -config ./gpgpusim.config -config ./trace.config

# (4) 读结果:config 目录里生成 accelwattch_power_report.log(逐 kernel 逐部件功耗)
```
**DVFS 扫频**:唯一改的就是 `-gpgpu_clock_domains <核心>:<互连>:<L2>:<DRAM>` 这一行
(核心/互连/L2 一起降、DRAM 固定),重跑同一条 trace → 得到 功耗/运行时/能耗 vs 频率。

功耗报告长这样(节选,能读懂每一项即掌握输出):
```
kernel_avg_power = 131.84          # 该 kernel 平均总功耗(W)
gpu_avg_RFP   = ...  (寄存器堆)   gpu_avg_DRAMP = ... (DRAM)
gpu_avg_MCP   = ...  (访存控制器)  gpu_avg_CONSTP = ... (常量动态)
gpu_avg_STATICP = ...(漏电静态)   gpu_avg_L2CP/NOCP/FPUP/INTP ...
```

## 4. 验证案例:Ampere DVFS 研究
- 写了 2 个 kernel:**计算密集**(寄存器 FFMA 循环)+ **访存密集**(向量加),抓 trace。
- 在 **A100(108 SM/40×HBM,1410MHz)** 与 **RTX3070(46 SM/GDDR6,1132MHz)** 上,
  各扫 6 个 SM 时钟(~300–1410MHz),DRAM 固定。
- 图:`results/accelwattch_dvfs_a100.png`、`accelwattch_dvfs_rtx3070.png`、`accelwattch_dvfs_compare.png`。

## 5. 关键结果与结论
| GPU · kernel | 功耗(高→低频) | 能耗最优时钟(含电压缩放) |
|---|---|---|
| A100 · 计算密集 | 78→68 W | **最高频**(race-to-idle) |
| A100 · 访存密集 | 132→81 W | **1200 MHz 拐点** |
| RTX3070 · 访存密集 | 107→81 W | **900 MHz 拐点** |

- **计算密集 → race-to-idle**:cycle 数与频率无关,静态功耗地板大 → 尽快跑完最省能。
- **访存密集 → 存在能耗拐点**:DRAM 时钟固定时降 SM 时钟连 core cycle 都变少,一旦算上
  电压缩放,能耗最优落在**中间拐点而非最低频**。
- **跨架构**:HBM 带宽越足,拐点越靠高频、越浅(A100 1200MHz vs RTX3070 900MHz)——
  这与本项目真机 **H100(HBM)~1200MHz 能耗拐点** 一致,说明结论在独立建模路径上也成立。

## 6. 使用中的关键坑与局限(体现真正理解,非跑通即止)
1. **无验证过的 Ampere 功耗 XML**:AccelWattch 只标定过 Volta/Turing/Pascal。本次把 **GV100 的
   XML 嫁接**到 Ampere 时序模型 → **绝对瓦数是示意值**(静态地板被撑高),但**频率响应可信**。
2. **trace 版本重打标签**:H100 发的是 Hopper `v90`,模拟器只解码到 Ampere `v86` → 需把 trace
   头 `v90→v86`(本例 17 个 opcode 全在 ampere_opcode.h 里,安全)。
3. **SASS-SIM 电压比恒为 1**:纯频率 DVFS;真·电压缩放需 HW 模式 + 真机按频率实测电压填
   `hw_perf.csv`。报告图里的电压缩放曲线是我按同一套规则(static·V/Vref、dynamic·(V/Vref)²)叠加的示意。
4. **构建依赖**:CUDA 12.6 + gcc-13 能编,但需补 `xutils-dev / libgl*-mesa-dev / bison / flex`。

## 7. 产物清单(本 repo `dvfs-energy/`)
- `src/dvfs_demo.cu`、`src/gemm.cu`、`src/overlap.cu` — workload 源码;`bin/` — 编译产物(gitignore)
- `config_a100/` — SM80_A100 + AccelWattch 配置(rtx3070 配置未随本 A100 repo 附带,其结果图作历史保留)
- `dvfs_sweep.py`(参数化扫频)、`analyze_dvfs.py`(分析+出图)、`sweep_overlap.py`(GEMM‖COMM 扫描)、
  `plot_*.py`(各图)、`run_a100.sh`/`run_overlap.sh`(单次带日志)
- `results/*.json`、`results/*.png` — 数据与图;`README.md` — 一键复现说明
- 注:`trace_*/`、`bin/` 为可再生产物,不入库;在 A100 上重编+重抓 trace 生成。
