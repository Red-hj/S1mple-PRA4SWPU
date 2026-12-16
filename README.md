# S1mple · 先导杯校内赛

西南石油大学｜二维地震断层分割推理优化 · PyTorch / DCU

[分工与实验安排](docs/team-plan.md) · [官方赛题与评分规则](docs/competition.md) · [平台手册](docs/platform-baseline-handbook.pdf) · [官方资源包](https://github.com/ziyang22/PRA4SWPU/releases/latest)

## 最终评测注意事项

每轮由独立 Python 进程导入 `submission/main.py` 并调用 `main(input_path, output_path, device)`。完成推理、回传、写盘和关闭文件后，让函数正常返回。**提前退出即使返回码为 0 也判失败。** 计时到进程退出，包含加速卡上下文销毁。详见[官方补充公告](docs/competition.md#官方补充公告--评测进程与退出计时)。

## 第一轮任务

| 成员 | 负责范围 | 第一份交付 | 建议分支 |
| --- | --- | --- | --- |
| Red-hj | 模型与精度、最终选型 | Q01 统一验证划分，对照 0.4、0.5 和其他阈值的累计 Dice | `model/q01` |
| fyh | DCU 平台与推理加速 | E00 跑通验证，保存设备信息、指标和原始推理包，再测启动与前向耗时 | `perf/e00` |
| xqs | 独立评测、集成与报告 | E00 在独立目录检查包结构和输出，记录三次新进程耗时 | `eval/e00` |

## 从零开始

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
