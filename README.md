# LeRobot_VLA

基于 [Hugging Face LeRobot](https://github.com/huggingface/lerobot) 的 VLA 工程分支（fork），面向 **XLeRobot**（SO-101 双臂 + 两轮底盘）的模仿学习 / 遥操作，以及 **SmolVLA / PI0 / PI05 / RT1** 等策略的训练与部署。

> 上游项目：huggingface/lerobot（Apache-2.0）。本仓库在完整上游历史之上叠加了 XLeRobot 机器人适配、策略改动、PI0/PI05 训练脚本和树莓派端部署代码。

## 仓库内容

| 路径 | 内容 |
|---|---|
| `src/lerobot/` | LeRobot 主体源码（含本分支的修改与新增） |
| `src/lerobot/policies/rt1/` | **RT1 策略**实现（configuration / modeling / processor），已注册进 `policies/factory.py` 和 `policies/__init__.py` |
| `src/lerobot/robots/xlerobot/` | XLeRobot 机器人 + 相机配置（V4L2 + MJPG；`/dev/left_wrist_cam`、`/dev/right_wrist_cam`、`/dev/head_cam`） |
| `99-xlerobot-udev.rules` | 工作站 udev 规则：相机/串口按物理 USB 口固化符号链接 |
| `pi05/` | PI0 / PI05 训练与推理脚本（5090 单卡/双卡、green_in_box、red_in_box、clear_table 等任务） |
| `pi_robocrew/` | 树莓派端 **RoboCrew LLM Agent + SmolVLA 策略服务器** 联调代码，详见 [`pi_robocrew/ROBOCREW_INTEGRATION.md`](pi_robocrew/ROBOCREW_INTEGRATION.md) |
| `examples/`、`tests/`、`docs/` | 上游 LeRobot 自带示例 / 测试 / 文档 |

## 相对上游的主要改动

- **RT1 策略接入**：新增 `src/lerobot/policies/rt1/`，在策略工厂注册 `rt1`，并生成 `train_rt1_green_v3.sh` 训练脚本。
- **PI0 / PI05**：bf16 下直接构建子模块（避免 fp32 峰值内存）；safetensors 逐张量 mmap 加载（`safe_open` + `assign=True`），加载 14GB 检查点不再爆内存；修复 LoRA / dtype 对齐问题。
- **XLeRobot**：相机配置改用 V4L2 后端；`motors_bus` 关/开扭矩增加重试；`lerobot_record` 修复空 episode 保存崩溃；`rollout` 改为 2s 窗口平均帧率告警，并支持 `ROLLOUT_TIMING=1` 计时日志。
- **OpenCV**：`Cv2Backends` 增加 `FFMPEG`。
- **pi05/**：新增训练 / 推理 / 数据下载脚本（含 green_in_box 系列）。
- **pi_robocrew/**：树莓派端完整联调代码——右臂 6 关节校准、设备符号链接、两轮底盘驱动、LLM Agent → SmolVLA 策略服务器（gRPC :8080）端到端链路。

## 分支说明

- `main`：本分支，完整 LeRobot 上游历史 + 本地全部改动（主开发线）
- `lerobot-main`：早期 squash 代码快照
- `green_loop_v2`：green_loop_v2 数据采集 / 训练脚本快照

模型权重、数据集、运行输出等大文件（`good/`、`pi05/base_models/`、`rl/`、`World_Model/deps/`、`XLeRobot/`、`SOARM…/` 等）不入库，见 `.gitignore`。

## 快速开始

```bash
# 安装（上游方式）
pip install -e .

# 例：训练脚本在 pi05/scripts/ 下（按需修改数据路径与 GPU 设置）
bash pi05/scripts/run_pi05_green_in_box.sh

# 策略服务器（工作站端，供树莓派远程调用）
python -m lerobot.async_inference.policy_server --host=0.0.0.0 --port=8080 --fps=30

# 树莓派端 RoboCrew Agent（用法详见 pi_robocrew/ROBOCREW_INTEGRATION.md）
python pi_robocrew/agent_green.py
```

## 树莓派 RoboCrew 联调（pi_robocrew/）

- `agent_green.py`：LLMAgent（OpenAI 兼容端点）→ `pick_green_cube` VLA 工具 → SmolVLA 策略服务器（gRPC :8080）→ 右臂
- `single_arm_servo.py`：单臂（无头/左臂）ServoControler 替身，避免 RoboCrew 0.4.0 的 head_bus 崩溃
- `drive/drive2.py`：两轮底盘差速驱动（电机 9/10，速度 / 时长 / 步数 + 相机快照）
- `drive/arm_step.py`：单关节小步微调（附带腕部相机快照）
- `drive/wheel_test2.py`：轮子通断 / 电压 / 负载自检
- `99-robocrew-arm.rules`：树莓派端 udev 符号链接（`/dev/arm_right`、`/dev/camera_right|left|center`）

已知坑（lerobot 0.6 ↔ 0.7 协议差异、相机键名 `camera1`、校准安装路径等）见 `pi_robocrew/ROBOCREW_INTEGRATION.md`。

## License

Apache-2.0（沿用上游 LeRobot；第三方组件见各自许可）
