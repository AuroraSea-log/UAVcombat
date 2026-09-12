# UAVcombat

`UAVcombat` 是按论文第三至第五章共享的二维无人机近距对抗基础环境整理的 Python 包。环境层保持轻量、可重复、可配置；PyTorch 相关代码独立放在训练/算法模块中；可视化使用本地浏览器 Canvas，由 Python 标准库启动，因此便携版不依赖联网，也不需要额外 GUI 框架。

## 论文对应的默认公共环境

- 空域：`3000 m × 3000 m`，坐标范围 `[0,3000] m × [0,3000] m`
- 决策周期：`Δt = 0.25 s`
- 速度范围：`30–240 m/s`
- 最大加速度：`100 m/s²`
- 最大转向角速度：`π/2 rad/s`
- 有效攻击距离：`450 m`
- 有效攻击半角：`28°`
- 连续满足锁定条件 `3` 个决策步后命中
- 单回合最大 `260` 步
- 障碍物接触反弹；空域边界不反弹，出界方立即判负
- 公共固定障碍物：`(1500,1480,230)`、`(800,840,170)`、`(2240,800,180)`、`(880,2160,160)`、`(2180,2120,170)`，单位 m
- 非合作方策略在论文中由 `15` 轮交替优化生成
- 第 4 章反制实验：双方最小初始距离 `480 m`，联合状态 `33` 维，离散动作 `9` 种

> 说明：论文写明了 33 维状态包含的语义组，但没有给出完整的逐索引序列化表。本工程在 `UAVCombatEnv.observation33()` 中给出固定、对称、可复现的 33 维实现，并在源码中逐项说明。第五章提到碰撞终止，但未给出机体碰撞半径，因此 `collision_distance_m=30` 属于工程实现参数，可自由调整；它默认不会改变第二至第四章公共环境规则。

## 直接运行

```bash
python -m pip install -e .
python -m uavcombat
```

浏览器会自动打开本地 `UAVcombat` 控制台。支持：

- 播放 / 暂停 / 单步 / 重置；
- 随时修改随机种子，并给场景填写可读名称；
- 固定论文障碍物与随机障碍物切换；
- 修改障碍物数量、最小/最大半径；
- 修改有效攻击距离、攻击半角、最大步数；
- 0.5× / 1× / 2× / 4× 仿真速度；
- 攻击扇区、轨迹、锁定过程、视线遮挡、出界与结果可视化。
- 在“双方策略”区域分别导入我方和对手的 `.pt` 文件。支持本工程的 `ActorCritic` checkpoint、保存的 `torch.nn.Module` 与 TorchScript；模型输出应为 9 个离散动作 logits。
- 在“多种子测试”区域按“名称, 数字种子”逐行填写，最多一次运行 100 个独立回合，并查看胜负与步数汇总。

## PyTorch

### 原实验策略导入

本系统已适配相邻实验项目 `UAVcombat/exports/importable_policies/` 中的 304 个独立策略。双击上级目录的 `start_with_experiment_policies.bat`，再展开页面“双方策略”选择 `.pt` 即可。此入口优先使用本机已有 PyTorch 的 Conda `A1` 环境；旧离线 EXE 不包含此次 Python 接口更新。

适配器重建实验的 53 维观测，按红/蓝角色选择自身状态，并自动转换两个系统相反的动作 6、7。导入前检查观测格式、9 动作输出及有限值，失败时保留原策略。旧 33 维 ActorCritic 接口仍可使用。

策略目录中的 `README.md` 和 `策略索引.csv` 说明了来源与导入方法。文件名的 `dcd_q` 等是发布方法，`bc` 等才是恢复策略；26 个辅助 Q 网络不能单独导入。本地没有原专家和固定对手的 20 个权重。适配确保推理接口一致，展示环境的动力学与 Chapter 5 不同，不能直接当作实验胜率复现。

接口测试（从本目录运行，使用安装了 PyTorch、pytest 和实验依赖的 Python）：

```powershell
$env:EXPERIMENT_ROOT = (Resolve-Path "../../UAVcombat").Path
python -m pytest -q -s
```

### 安装与示例

```bash
python -m pip install -e ".[torch]"
python examples/torch_policy_demo.py
python examples/chapter3_information_demo.py
python examples/load_demo_actor.py
```

工程中包括：

- `uavcombat.torch_models.ActorCritic`：33→9 Actor-Critic；
- `uavcombat.algorithms.ppo.PPOAgent`：离散动作 PPO 基础实现；
- `uavcombat.algorithms.abc_em.ABCEMInformationModel`：预测熵 + 相邻克隆学习进展 + 访问次数奖励；
- `uavcombat.algorithms.vbrs.VBRSShaper`：终局效用主价值 + 塑形辅助价值 + 自适应塑形系数；
- `uavcombat.algorithms.dcd_q.DCDQSelector`：近优动作筛选 + 滑动窗口动态反占用选择。

`models/strategies/demo_actor.pt` 另外提供了一个用 PyTorch 对演示机动策略做监督模仿得到的轻量 checkpoint，便于直接测试模型加载链路；它不是论文原始训练权重。启动带 PyTorch 的版本后，程序会自动将它作为双方默认策略，也可以在界面中导入该文件。

这些模块是与论文实验流程对齐的可运行研究代码骨架。论文没有附第三、四章训练得到的原始 checkpoint，因此工程不能声称重建论文中相同的策略权重；你可以把自己的 checkpoint 接到该接口继续训练/复现实验。

## Windows EXE

仓库提供两种方式：

1. `build_windows.bat`：生成只含可视化仿真的 `dist\UAVcombat.exe`，体积较小；
2. `build_windows_with_torch.bat`：把 PyTorch 也收进 EXE，体积会显著增大。

需要导入 `.pt` 策略时请使用第二种构建方式；不含 PyTorch 的轻量 EXE 仍可运行场景仿真，但会提示安装 PyTorch。

本次交付另外附带一个 Windows x64 便携运行包，其中 `UAVcombat.exe` 与 Python 嵌入式运行时放在同一目录，不需要安装 Python。建议直接解压整个便携包后运行 EXE，不要单独移动 EXE。

## 目录

```text
UAVcombat/
├─ uavcombat/
│  ├─ env.py              # 统一二维对抗环境
│  ├─ config.py           # 论文默认参数 + 可编辑参数
│  ├─ policies.py         # 可视化演示双方机动策略
│  ├─ webapp.py           # 本地可视化服务
│  ├─ torch_models.py     # PyTorch Actor/Critic/Clone/Value
│  ├─ algorithms/         # PPO / ABC-EM / VBRS / DCD-Q 组件
│  └─ static/index.html   # 可视化前端
├─ configs/thesis_public.json
├─ examples/
├─ tests/
├─ build_windows.bat
└─ build_windows_with_torch.bat
```

## 测试

```bash
python -m pip install pytest
pytest -q
```
