# AccelWattch DVFS learning example (Ampere)

A minimal, reproducible run of **AccelWattch** (the power model inside GPGPU-Sim 4.2 /
Accel-Sim) on the **A100 (SM80)** timing model, sweeping the SM clock to study DVFS.
AccelWattch is a *simulator*: the target GPU is modeled from a config file. Traces are
captured on a real A100, so they are native Ampere `binary version = 86` — no retag needed.
(This repo lives at `dvfs-energy/` inside the accel-sim-framework fork; scripts derive all
paths from their own location, so run them from anywhere.)

## What this shows
For a compute-bound and a memory-bound kernel, how modeled power / runtime / energy
respond to lowering the SM/core clock (DRAM clock held fixed). See `results/accelwattch_dvfs.png`.

## Pipeline
```
src/dvfs_demo.cu                       # 2 kernels: FFMA loop (compute) + vector add (memory)
  -> nvcc -arch=sm_80                  # bin/dvfs_demo  (A100)
  -> NVBit tracer (tracer_tool.so)     # trace_main/traces/*.trace  (on the real A100)
  -> post-traces-processing            # *.traceg + kernelslist.g  (native v86, no retag)
  -> accel-sim.out + config_a100/      # SM80_A100 timing + AccelWattch SASS-SIM power
  -> dvfs_sweep.py                      # sweep SM clock, collect power+cycles
  -> analyze_dvfs.py                    # decompose static/dynamic, V(f) overlay, figure
```

Reproduce (first build the sim: `source gpu-simulator/setup_environment.sh && make -j` in the
fork root, and build the NVBit tracer under `util/tracer_nvbit/`):
```bash
cd dvfs-energy
# A100 (Ampere datacenter, 108 SM / 40x HBM). Defaults already target A100:
python3 dvfs_sweep.py --clocks 1410 1200 900 700 500 300
python3 analyze_dvfs.py    # tables + results/accelwattch_dvfs_{a100,compare}.png
```
> The `results/accelwattch_dvfs_{rtx3070,compare}.png` figures + `*_rtx3070.json` are kept as
> **historical** cross-GPU data from earlier runs; the `config_rtx3070/` config itself is not
> shipped in this A100-focused repo (pass `--config-dir` to a SM86 config to regenerate it).

## Configs
`config_a100/` = `SM80_A100` (108 SM, 40× HBM, nominal 1410 MHz, DRAM 1512; `-network_mode 2`,
no icnt file) = stock timing model + appended AccelWattch power lines
(`-power_simulation_enabled 1`, `-power_simulation_mode 0`, `-accelwattch_xml_file ...`).
The historical comparison target was `SM86_RTX3070` (46 SM, GDDR6, nominal 1132 MHz, DRAM 3500.5).

DVFS knob: `-gpgpu_clock_domains <core>:<icnt>:<L2>:<DRAM>`. Sweep sets core=icnt=L2
together, DRAM fixed ("SM-clock DVFS").

## IMPORTANT caveats (this is a *learning* run, not a validated Ampere power number)
1. **No validated Ampere power XML exists.** AccelWattch was tuned (MICRO'21) for Volta /
   Turing / Pascal only. We graft the **Volta GV100** `accelwattch_sass_sim.xml` onto the
   Ampere timing model. Absolute watts are therefore *illustrative* (the GV100 XML is a
   ~300 W-class chip → inflated static/const floor). The *frequency response* — the DVFS
   physics we care about — is faithful.
2. **A100 traces are native Ampere (v86)** — decoded directly, no retag. (The earlier H100
   path emitted Hopper v90, which the simulator can't decode; it required retagging v90→v86,
   valid only because every opcode in those simple kernels also exists in `ampere_opcode.h`.
   Running on A100 removes that step.)
3. **SASS-SIM pins voltage ratio = 1.** In `power_simulation_mode 0`, AccelWattch's
   `-dvfs_enabled` voltage scaling is inactive (voltage comes from measured `hw_perf.csv`
   only in HW/HYBRID mode). So the raw sweep is **frequency-only** DVFS: dynamic power ~ f,
   static/const flat. `analyze_dvfs.py` adds a modeled Ampere V(f) to show the
   voltage-scaled curve (static·(V/Vref), dynamic·(V/Vref)²) — the same rule AccelWattch
   applies in HW mode.

## Key results (SM clock high → 300 MHz)
| GPU · kernel | power (freq-only) | dyn slope | energy-optimal clock (voltage+freq) |
|---|---|---|---|
| RTX3070 · compute | 80 → 66 W | 13.3 mW/MHz | **max** (race-to-idle) |
| RTX3070 · memory  | 107 → 81 W | 24.3 mW/MHz | **900 MHz** (knee) |
| A100 · compute    | 78 → 68 W | 9.2 mW/MHz | **max** (race-to-idle) |
| A100 · memory     | 132 → 81 W | **45.1 mW/MHz** | **1200 MHz** (knee) |

Cross-GPU (`accelwattch_dvfs_compare.png`): the memory-bound energy knee sits at a **higher,
shallower** clock on A100 (1200 MHz) than RTX3070 (900 MHz) — A100's 40× HBM bandwidth means
its memory kernel is barely core-cycle-bound, so clocking down helps runtime less even though
its memory *power* falls fastest (steepest dyn slope). The knee still exists on both. This
lines up with the real H100 (also HBM) ~1200 MHz knee in [[h100-freq-insensitivity-findings]].

Lessons, both of which match the real-H100 measurements in this project:
- **Compute-bound wants to race to idle**: cycles are frequency-independent, so a large flat
  static-power floor makes finishing fast the energy-optimal choice.
- **Memory-bound is DVFS-friendly**: at fixed DRAM clock, lowering the SM clock even *reduces*
  core cycles (DRAM-limited), so power falls with little runtime cost — and once voltage
  scaling is included the energy minimum moves to an intermediate "knee" clock (~900 MHz here),
  not the minimum clock. This is the simulator reproducing the same U-shaped energy-vs-clock
  behavior we measured on the H100 (HBM saturation knee).
