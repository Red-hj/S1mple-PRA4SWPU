# 高性能线（hperf）· R15A 内核与宿主侧候选 · 2026-12-23

对照包：冻结的 `R15A.zip`（sha256 `05cf78064c448c427de66c318100ba714992849e9046288b2466f9262b3f9f2d`，单卡 0.276095s / 43.23× / Dice 0.687932，作业 1499662）。
目标：同卡端到端 ≤0.11935s（100×，相对 E00 11.935051s）。

本目录是 hperf 候选的源码与说明，**不进入主分支的提交包**，供 speed 线 A/B 验证后取用。全部候选都是对冻结 `main.py` 的纯文本 patch（`src -> src`），不改数值、阈值、控制流。

## 文件

| 文件 | 作用 |
| --- | --- |
| `hperf_patches.py` | 四个内核候选 `patch_s1g / patch_s2g / patch_mhsa40 / patch_lin8`，各自 `src -> src`，幂等；内置本地自检（`python hperf_patches.py`，需设 `R15A_ZIP` 指向冻结包） |
| `host_trim.py` | `patch_trim`：去掉 `pathlib`、`ast` 两个 import（改 `os.path` + 迷你 NPY header 解析器），同样 `src -> src` |
| `run_hperf.py` | BW 运行入口：复用被验证过的 A/B 框架（5 组掩码零差异校验 + 8 对平衡 AB/BA 新进程计时），候选表即上面 5 个 |
| `run_hperf.slurm` | 单节点单卡 8 分钟作业模板，产物 `r15-hperf1-<jobid>.json` |

BW 用法（与既有候选包同一套流程，只换 zip/slurm）：

```bash
mkdir r15-hperf1 && cd r15-hperf1
# 将本目录 4 个文件与 speed 线 A/B 框架（compare_multi.py、hsa_engine.cpp）解压/复制到同层
sbatch run_hperf.slurm <R15A.zip 路径> <官方 data.npy 路径>
```

## 候选与依据

分阶段探针（作业 1507812 逐层、1508063 分阶段）与按 FLOP 核算显示：400 张 GPU 计算约 92ms，其中 conv3x3 家族（s1/s2 共 14 层）约占 57ms，实测效率只有 0.10–0.50 TFLOPS（例：`dec1_0` 5.90ms、`dec2_0` 5.97ms、`dec3_0` 6.27ms、`dec1_1+head` 4.64ms），怀疑被每个输入通道两次 `__syncthreads` 与全局加载延迟卡住、占用率低；8×8 组（`br_dil` 9.24ms 1.28 TFLOPS、`br_post` 7.19ms 1.64 TFLOPS）与 `down5` 4.86ms 之外，`qkv` 2.68ms（0.29 TFLOPS）、`mhsa` 3.81ms（0.11 TFLOPS，device.bin ELF 显示 `mhsa_rel2d_kernel` private_segment_fixed_size=528，存在寄存器溢出 scratch）是明显低效点。

| 候选 | 改动 | 预期 |
| --- | --- | --- |
| `trim` | `from pathlib import Path` → `os.path`；`import ast` → 迷你 NPY header 解析（无 eval，仍对 `>`/`|`/fortran_order 报错一致） | Linux `import main` 省约 12–18ms（本机 Windows py3.9 实测 77.2→37.2ms） |
| `s1g` | 新核 `conv3x3_s1_relu_g_kernel`：删除 `__shared__ src/wt` 与每 ic 两次 `__syncthreads`，每线程直接读 4×4 全局窗口 + 每输出通道 9 个权重；线程映射、参数表、launch 网格完全沿用原核，仅替换内核符号 | 目标 s1 共 11 层，是最大一刀 |
| `s2g` | 新核 `conv3x3_s2_relu_g_kernel`：同上，stride-2 版，每线程 5×5 窗口（对应 2×2 输出） | 目标 4 个下采样层（`down5` 4.86ms 等） |
| `mhsa40` | 新核 `mhsa_rel2d_hd40_kernel`：hd=40、n_tok=64 编译期常量 + `#pragma unroll`，`q_vec/acc_v` 留寄存器；K/V 整块（40×64×2=20KB）进 LDS，wave 内广播读；仅 `heads==4 && hd==40 && b_tok==64` 走新核，否则回退原核 | mhsa 3.81ms → 预计 <1ms |
| `lin8` | 新核 `conv1x1_linear8_kernel` / `conv1x1_res_relu8_kernel`：每线程 8 个输出通道（输入读 1 次复用 8 次），256 线程块 = 4 组 × 64 个空间位；仅 `b_tok==64` 且 `co % 32 == 0` 走新核 | qkv 2.68ms + res（未单列）各省约 1–2ms |

### 补丁作用范围（重要）

`R15A.zip` 里 `submission/main.py` 与 `submission/build_kernel.py` **各自带一份 `Q11_KERNEL_SRC`**；BW A/B 框架会把候选 patch 同时套到这两份源码上，再由 `build_kernel.py hip` 编译 `device.bin`。因此：

- 内核类 patch（`s1g/s2g/mhsa40/lin8`）在 `main.py` 上做两件事：在 `Q11_KERNEL_SRC` 的 `// Global 8x8 Multi-Head` 前注入新核 + 改 `run_buffers` 的 `acc.func`/`acc.launch`；在 `build_kernel.py` 上只做注入新核（保证新核真的编进 `device.bin`）。两者都可重复施加（幂等）。
- `trim` 只改运行时 `main.py`；对 `build_kernel.py` 原样返回（`build_kernel.py` 不进运行时 import）。

### 逐位一致性做法

所有新核保留原核的逐输出累加顺序与表达式文本：`ic` 升序、`sum[k][j] += a0*w0 + a1*w1 + ... + a8*w8`（左结合、9 项树形不变）、`bias` 初值相同；`mhsa40` 的 `dot` 按 `d=0..39` 顺序、`ki` 升序、`expf(m_val-score)` 与 rescale 分支逐行同原核；`lin8` 为 `acc = b[oc]` 后按 `ic` 升序 `acc += x*weight`，res 版再 `acc + res` 后 ReLU。`s1g/s2g` 的越界零值与原 LDS tile 的 0.0f 等价。

## 已验证 / 未验证

已做（本地 RTX 4060，CUDA 路，仅作相对信号，不等于 BW 正式计时）：

- patch 施加成功、幂等、`compile()` 通过；5 个叠加后仍通过。
- numpy 线程映射/窗口公式对拍：s1 尺寸 128×128、17×13、16×16、33×32；s2 输入 128×128、34×26、32×32、64×64，含边界与像素覆盖率检查。
- **本地 CUDA 端到端 400 张：`s1g`、`s2g`、`mhsa40`、`lin8`、四者合并、`trim`+四者合并，输出掩码与冻结 R15A 逐像素差异均为 0**（Dice 0.699589 一致）。
- **按 BW 实际流程复验**：patch 同时套到 `main.py` 与 `build_kernel.py`（`fn(build_kernel) == 直接注入` 逐字节相等）；`all4` 与 `trim+all4` 用新 `build_kernel.py` 重新编译 CUDA `device.bin`（187040 B）→ 跑 400 张 → 差异 0。
- 本地进程内重复计时（6 次取后 5 次最小/中位，毫秒）：orig 211.4 / 218.1；s1g 208.3 / 210.8；s2g 203.1 / 204.8；mhsa40 194.8 / 197.5；lin8 196.3 / 199.0；四者合并 203.9 / 206.3。噪声大、RTX 4060 与 DCU 差异大，**只说明方向不为负，收益必须在 BW 同卡 A/B 上判定**。

未做 / 待测：

- BW 同卡 5 组掩码校验与 8 对 AB/BA 计时：hperf1、hperf2 均已回填（见上节）。`trim` 有效；四核 `s1g/s2g/mhsa40/lin8` 在 DCU 上为负收益或持平。
- DCU（gfx936）上 `s1g/s2g` 实测更慢：直读全局窗口路线未奏效；若再做内核侧，需转向寄存器分块（多像素×多输出通道外积）方向，或改从 host 侧/HSA 直连接榨取。

## hperf2：宿主侧 slim 候选（单独一个包 / job）

文件：`slim_entry.py`（来自 local-bench 会话的提案，原样）、`hperf_slim.py`（加守卫的封装）、`run_hperf2.py`、`run_hperf2.slurm`；与 `compare_multi.py`、`hsa_engine.cpp`、`hperf_patches.py`、`host_trim.py` 同层解压后 `sbatch run_hperf2.slurm <R15A.zip> <data.npy>`。

| 候选 | 改动 | 说明 |
| --- | --- | --- |
| `trim_slim` | `host_trim` + 删运行时 `Q11_KERNEL_SRC` 字面量（`KERNEL_SRC=""`）+ 去 `run_buffers` 末尾 `acc.free(slab)` | AOT 下 `device.bin` 才是真正内核来源，字面量只是 `import main` 时的解析负担；no-free 让驱动在进程退出时回收 slab（仍符合“进程自行退出”的计时口径，是否有收益以同卡 A/B 为准） |
| `trim_slim_all4` | 上面 + `s1g/s2g/mhsa40/lin8` | 一次量到全部叠加的总收益 |

守卫原因：A/B 框架会把 patch 同时套到 `main.py` 与 `build_kernel.py`，而 `build_kernel.py` 必须保留 `Q11_KERNEL_SRC` 才能编译 `device.bin`。`hperf_slim.py` 只对含 `def read_nhw(` 且含 `def run_buffers(` 的运行时模块执行 drop-literal / no-free，`build_kernel.py` 原样返回；all4 的内核注入照常在两边都做。本地 CUDA（RTX 4060）按同流程重编并跑 400 张，`trim_slim`、`trim_slim_all4` 掩码差异均为 0。DCU 实测见下节。

## BW 实测结果（DCU 同卡 A/B，compare_multi 框架）

### hperf2 作业 1508439（节点 a02r1n9，报告 `r15-hperf2-1508439.json`）

| 候选 | 掩码差异（5 组全 0） | 原臂均值 ms | 候选均值 ms | 中位配对节省 ms | 配对更快 |
| --- | --- | --- | --- | --- | --- |
| `trim_slim` | 0 / 0 / 0 / 0 / 0 | 313.183 | 270.360 | 34.650 | 16/16 |
| `trim_slim_all4` | 0 / 0 / 0 / 0 / 0 | 303.760 | 372.071 | -67.761 | 0/16 |

- `trim_slim`（trim + 删运行时内核字面量 + nofree）在 DCU 上掩码零差异，端到端较同作业原臂快约 13.7%，16 次配对节省全部为正。
- `trim_slim_all4`（再叠 `s1g/s2g/mhsa40/lin8`）掩码零差异，但中位反而慢 67.76ms、16 对全负：四核在 DCU 上叠加为负收益；四核各自的单独收益由 hperf1 作业单独探针，结果待回填。
- 计时口径：独立新进程启动到 `main()` 正常返回、输出关闭、进程自行退出；8 对平衡 AB/BA、正反两个方向共 16 次配对。表内绝对时间为该作业原臂，非正式 E00 加速比。

### hperf1 作业 1509443（`trim / s1g / s2g / mhsa40 / lin8` 单独探针，报告 `r15-hperf1-1509443.json`）

| 候选 | 掩码差异（5 组全 0） | 原臂均值 ms | 候选均值 ms | 中位配对节省 ms | 配对更快 | 结论 |
| --- | --- | --- | --- | --- | --- | --- |
| `trim` | 0 / 0 / 0 / 0 / 0 | 306.797 | 268.576 | 36.335 | 15/16 | 有效，保留 |
| `s1g` | 0 / 0 / 0 / 0 / 0 | 311.147 | 377.199 | -70.937 | 0/16 | 变慢，弃用 |
| `s2g` | 0 / 0 / 0 / 0 / 0 | 306.824 | 334.278 | -35.689 | 2/16 | 变慢，弃用 |
| `mhsa40` | 0 / 0 / 0 / 0 / 0 | 316.097 | 307.652 | -1.097 | 8/16 | 基本持平，暂弃用 |
| `lin8` | 0 / 0 / 0 / 0 / 0 | 302.446 | 309.833 | -6.864 | 6/16 | 变慢，弃用 |

- 四核在 DCU 上全部为负收益或持平，与 hperf2 `trim_slim_all4` 变慢一致；s1g/s2g 的直读全局窗口在 DCU 上未摆脱延迟瓶颈，反而更慢。
- `trim` 单独收益（中位 36.335ms）与 hperf2 `trim_slim`（34.650ms）基本重合：drop-literal / nofree 在 DCU 上没有叠加出额外收益。
- 当前 hperf 线保留候选：`trim`（可叠加 `trim_slim` 的 slim 两项，二者掩码均零差异）；四核不再进入组合。

## 给 HSA 直连（ab4/ab5）的旁注（未验证，供排查）

1. 若报 `Input must contain finite values`：该标志只由 `zscore_prep_kernel` 写 `err_flag[0]`，来自 `d_raw` 内容或 `d_err` 初值。先用最小 smoke 确认 `hsa_memory_copy` 对普通 ctypes/bytearray 宿主指针的 h2d/d2h 真实生效；再核对 `unpack` 核 kernarg 拷贝长度（`ksize` 与打包 `off` 及尾部对齐字节）和 `zero_i32` 的目标偏移。
2. `hsa_queue_create(..., UINT32_MAX, UINT32_MAX, ...)` 文档允许"不指定"；但 `mhsa` 原核 private_segment_fixed_size=528，若裸 AQL 队列的 scratch 未按此备好，可能只在该核异常——可用 `mhsa40`（无 scratch）或临时替换 mhsa 做二分。
3. kernarg 环取自 fine 池（宿主内存，GPU 走总线读）；若该 fine 池默认不被 GPU 可见，需 `hsa_amd_agents_allow_access`，或改用带 `KERNARG_INIT` 标志的池。