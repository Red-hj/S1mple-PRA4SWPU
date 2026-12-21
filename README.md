# S1mple · 先导杯校内赛

西南石油大学｜二维地震断层分割推理优化 · PyTorch / DCU

[分工与实验安排](docs/team-plan.md) · [官方赛题与评分规则](docs/competition.md) · [平台手册](docs/platform-baseline-handbook.pdf) · [官方资源包](https://github.com/ziyang22/PRA4SWPU/releases/latest)

## 12 月 21 日分工 · 两人开发，xqs 专做 PPT

**当前主候选为 Q01 + S01，固定阈值 0.25、batch 16、FP32。** fyh 的 [S01](docs/s01.md) 和 [S03](docs/s03.md) 已合入。BW DCU 同卡三轮完整耗时均值从 9.132543 秒降至 8.665294 秒，缩短 5.12%，验证与测速掩码均一致。最后还需独立验收交付包。

| 成员 | 剩余工作 | 交付 |
| --- | --- | --- |
| Red-hj（队长） | 接手 F01 独立复测、精度核对与最终选型，汇总优化报告和附件，负责提交 | 验收记录、唯一提交版、报告定稿和个人 PPT 素材 |
| fyh（[alike-long](https://github.com/alike-long)） | 维护推理入口，完成性能复核、打包和问题修复 | 候选 ZIP、SHA-256、复现源码与命令、性能章节和个人 PPT 素材 |
| xqs（[TanMaiXunCha](https://github.com/TanMaiXunCha)） | 只负责 PPT 制作与排版 | 三份个人说明 PPT，各人核实自己的内容 |

[详细分工、交接步骤和验收清单](docs/team-plan.md) · 队内计划 12 月 21 日交包，22 日留作考试缓冲，23 日完成验收和材料定稿，24 日中午前提交。赛方要求 **12 月 25 日之前**提交，未公布具体时刻。

## 已完成的实验

| 版本 | 公开验证 Dice（后 320 张） | 用途与依据 |
| --- | ---: | --- |
| E00 原版 | 0.434674 | 原始对照，阈值 0.50，见 `980cfcb` |
| Q01 固定阈值 0.25 | **0.492221** | 已跨节点复测，作为回退。[阈值扫描](https://github.com/Red-hj/S1mple-PRA4SWPU/blob/model/q01/docs/q01.md) · [打包与复测](docs/model-results.md) |
| Q02 两组重训 | 0.489019 / 0.490529 | BCE、BCE + Soft Dice 各 50 轮，均未超过 Q01。[训练代码与命令](https://github.com/Red-hj/S1mple-PRA4SWPU/blob/model/q02/docs/q02.md) |
| Q03 邻域筛选 | 0.494042 | 同卡三轮均值比 Q01 多 65.6 ms，暂作备选。[误报分析](docs/q03.md) · [逐轮耗时](docs/q03-runs.csv) |

上述数据为队内验证，隐藏集成绩未知。[M01 轻量解码器](https://github.com/Red-hj/S1mple-PRA4SWPU/blob/model/m01/docs/m01.md) 已做本机对照，未纳入主候选。主分支已含 S01，推理模板仍为 0.50。**直接打包不会得到 0.25 的主候选**，请按[候选包制作步骤](docs/team-plan.md#候选包制作)操作。

## 最终评测注意事项

每轮由独立 Python 进程导入 `submission/main.py` 并调用 `main(input_path, output_path, device)`。完成推理、回传、写盘和关闭文件后，让函数正常返回。**提前退出即使返回码为 0 也判失败。** 计时到进程退出，包含加速卡上下文销毁。详见[官方补充公告](docs/competition.md#官方补充公告--评测进程与退出计时)。

## 从零开始跑主分支模板（0.50）

1. 克隆本仓库。另行下载官方 Release 中的 **PRA4SWPU.zip** 并解压到仓库外。只将其中的 `data/data.npy`、`data/label.npy`、`weights/baseline.pt` 复制到本仓库同名位置。两份数据各约 200 MiB。
2. 按[平台手册](docs/platform-baseline-handbook.pdf)第 4–5 页配置 Python 3.11 和 DCU 版 PyTorch。请保留本仓库的代码和配置。
3. 在平台仓库根目录运行以下命令，训练和推理交给分配到的计算节点。

```bash
source .venv-dcu/bin/activate
sbatch scripts/baseline.slurm
python scripts/package_submission.py --source submission_template --reference --output template-050.zip
```

验证通过后检查日志中的 `BASELINE_JOB=passed` 和 `outputs/slurm-<job_id>/evaluation/metrics.json`。打包脚本不会覆盖同名 ZIP。官方 benchmark 含预热，评测用时需要从新进程启动计到结果写完并退出。

## 协作约定

- 主分支保留可运行版本。没有写权限时，先 Fork **本仓库**，从个人分支向 `Red-hj/S1mple-PRA4SWPU:main` 发起 PR。注意核对目标仓库，避免误发给上游。
- 每个 PR 写明实验编号、对照版本、改动、指标与复现命令。未实测的字段写“待测”。精度固定使用后 320 张验证图，速度模拟使用前 400 张公开图，二者分别记录。
- 仓库公开。平台凭据、私有路径、未脱敏日志、提交包、数据与权重都留在仓库外或本地忽略目录。每人记录并解释自己的实际贡献，遵守官方参赛限制。

基线来源为 [ziyang22/PRA4SWPU](https://github.com/ziyang22/PRA4SWPU/tree/d768374401345c7468f3cfeb8b028ed66fda1ae3)。最终提交按赛方通知执行，GitHub 协作不代替正式提交。
