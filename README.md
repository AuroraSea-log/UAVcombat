# UAVcombat

二维无人机近距对抗仿真控制台，支持黑色网页界面、四旋翼无人机、攻击范围显示、轨迹显示、自定义障碍物数量和 PyTorch 策略加载。

## 快速启动

在 Windows 上双击：

```text
start_uavcombat.bat
```

它会优先使用本机 `A1` Conda 环境启动本地网页服务，并自动打开浏览器。

也可以手动运行：

```powershell
cd UAVcombat
python -m uavcombat
```

## 默认策略

可用策略位于：

```text
UAVcombat/models/strategies/demo_actor.pt
```

带 PyTorch 的环境启动时会自动加载该策略。没有 PyTorch 时，程序会自动回退到内置启发式策略。

## 场景配置

展开“场景参数”后，可以修改随机种子、障碍物数量、障碍物半径、攻击距离、攻击半角和最大决策步数。点击“生成场景”后生效。

## Windows 打包

带 PyTorch 的 EXE 构建脚本：

```text
UAVcombat/build_windows_with_torch.bat
```

轻量版 EXE 构建脚本：

```text
UAVcombat/build_windows.bat
```

## 说明

项目中的 `demo_actor.pt` 是用于演示策略加载链路的公开示例模型，不是论文原始训练权重。
