# S1mple · 先导杯校内赛

西南石油大学｜二维地震断层分割推理优化 · PyTorch / DCU

**M01 实验分支** · [轻量解码器、两组重训与复现步骤](docs/m01.md) · [本地逐轮结果](docs/m01-local.csv)。本机两组各 50 轮，M01 验证 Dice 为 0.473538，同预算原结构为 0.486907。暂保留 Q01。下表为此前的 DCU 结果。

[分工与实验安排](docs/team-plan.md) · [官方赛题与评分规则](docs/competition.md) · [平台手册](docs/platform-baseline-handbook.pdf) · [官方资源包](https://github.com/ziyang22/PRA4SWPU/releases/latest)

## 12 月 18 日更新

**赛方要求 12 月 25 日之前提交，未公布具体时刻。队内目标为 12 月 24 日中午前提交。** 除推理 ZIP、源码与模型优化报告外，每位成员各附一份说明个人工作的 PPT，共三份。详见[分工、交接和验收清单](docs/team-plan.md)。

| 成员 | 下一步 | 个人 PPT 重点 |
| --- | --- | --- |
| Red-hj（队长） | 整理 Q01–Q03 对照，交接模型与参数，复测后确定唯一提交版 | 为什么选 0.25，重训与邻域筛选的得失 |
| fyh（[alike-long](https://github.com/alike-long)） | 在 Q01 上分别测精简导入和 batch，交候选包与三轮耗时 | 改动前后的同卡数据和输出核对 |
| xqs（[TanMaiXunCha](https://github.com/TanMaiXunCha)） | 解压独立复测，检查正常返回与输出，汇总报告和附件 | 评测流程、复现证据与失败检查 |

## 已完成的实验

| 版本 | 公开验证 Dice（后 320 张） | 用途与依据 |
| --- | ---: | --- |
| E00 原版 | 0.434674 | 主分支模板，阈值 0.50，留作回退 |
| Q01 固定阈值 0.25 | **0.492221** | 当前提速对照，已跨节点复测。[阈值扫描](https://github.com/Red-hj/S1mple-PRA4SWPU/blob/model/q01/docs/q01.md) · [打包与复测](docs/model-results.md) |
| Q02 两组重训 | 0.489019 / 0.490529 | BCE、BCE + Soft Dice 各 50 轮，均未超过 Q01。[训练代码与命令](https://github.com/Red-hj/S1mple-PRA4SWPU/blob/model/q02/docs/q02.md) |
| Q03 邻域筛选 | 0.494042 | 同卡三轮均值比 Q01 多 65.6 ms，暂作备选。[误报分析](docs/q03.md) · [逐轮耗时](docs/q03-runs.csv) |

上述数据为队内验证，隐藏集成绩未知。主分支保留原版入口。复现 Q01 或 Q03 请按[候选包制作步骤](docs/team-plan.md#候选包制作)操作。

## 最终评测注意事项

每轮由独立 Python 进程导入 `submission/main.py` 并调用 `main(input_path, output_path, device)`。完成推理、回传、写盘和关闭文件后，让函数正常返回。**提前退出即使返回码为 0 也判失败。** 计时到进程退出，包含加速卡上下文销毁。详见[官方补充公告](docs/competition.md#官方补充公告--评测进程与退出计时)。

## 从零开始跑 E00 原版

1. 克隆本仓库。另行下载官方 Release 中的 **PRA4SWPU.zip** 并解压到仓库外。只将其中的 `data/data.npy`、`data/label.npy`、`weights/baseline.pt` 复制到本仓库同名位置。两份数据各约 200 MiB。
2. 按[平台手册](docs/platform-baseline-handbook.pdf)第 4–5 页配置 Python 3.11 和 DCU 版 PyTorch。请保留本仓库的代码和配置。
3. 在平台仓库根目录运行以下命令，训练和推理交给分配到的计算节点。

```bash
source .venv-dcu/bin/activate
sbatch scripts/baseline.slurm
python scripts/package_submission.py --source submission_template --reference --output E00.zip
```

验证通过后检查日志中的 `BASELINE_JOB=passed` 和 `outputs/slurm-<job_id>/evaluation/metrics.json`。打包脚本不会覆盖同名 ZIP。官方 benchmark 含预热，评测用时需要从新进程启动计到结果写完并退出。

## 协作约定

- 主分支保留可运行版本。没有写权限时，先 Fork **本仓库**，从个人分支向 `Red-hj/S1mple-PRA4SWPU:main` 发起 PR。注意核对目标仓库，避免误发给上游。
- 每个 PR 写明实验编号、对照版本、改动、指标与复现命令。未实测的字段写“待测”。精度固定使用后 320 张验证图，速度模拟使用前 400 张公开图，二者分别记录。
- 仓库公开。平台凭据、私有路径、未脱敏日志、提交包、数据与权重都留在仓库外或本地忽略目录。每人记录并解释自己的实际贡献，遵守官方参赛限制。

基线来源为 [ziyang22/PRA4SWPU](https://github.com/ziyang22/PRA4SWPU/tree/d768374401345c7468f3cfeb8b028ed66fda1ae3)。最终提交按赛方通知执行，GitHub 协作不代替正式提交。
