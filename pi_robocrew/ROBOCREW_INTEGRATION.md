# RoboCrew + SmolVLA green_v3 集成方案（2026-12-24）

## 架构（官方支持路径）

```
树莓派（机器人端）                        工作站 192.168.110.50（策略端，5090）
RoboCrew LLMAgent（语音/视觉/决策）  ⇄   lerobot.async_inference.policy_server
  ├─ /dev/arm_right   右臂舵机  (gRPC 8080)  └─ green_v3 SmolVLA 检查点 (CUDA)
  └─ /dev/camera_center / camera_right        checkpoints/last/pretrained_model
```

## 已装好并验证的环境

- Pi: `~/venvs/robocrew`（robocrew 0.4.0 + lerobot[async] 0.6.0 + torch/nvidia + langchain），
  导入验证通过；`robocrew-setup-usb-modules` 等 CLI 可用。
- Pi → 工作站 8080 网络联通已验证。
- 工作站 policy server 启动验证通过（`lerobot.async_inference.policy_server`）。

## 重要：0.4.0 与在线文档的路径差异

- `RobotCamera` 在 `robocrew.robots.XLeRobot.camera`（文档写的是 robocrew.core.camera）
- 其余一致：`LLMAgent`(core.LLMAgent)、`ServoControler`/`create_vla_single_arm_manipulation`(robots.XLeRobot.*)
- 现成参考：`site-packages/robocrew/robots/XLeRobot/xlerobot_LLM_agent.py`

## 工作站端启动 policy server

```bash
cd ~/hu/lerobot/good
PYTHONPATH=$PWD HF_HOME=$PWD/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
CUDA_VISIBLE_DEVICES=1 \
/home/zhoulin/miniconda3/envs/hupy3.12/bin/python -m lerobot.async_inference.policy_server \
  --host=0.0.0.0 --port=8080 --fps=30 --inference_latency=0.033 --obs_queue_timeout=1
```

## 树莓派端 agent 脚本骨架

```python
from robocrew.robots.XLeRobot.camera import RobotCamera
from robocrew.core.LLMAgent import LLMAgent
from robocrew.robots.XLeRobot.tools import (
    create_move_forward, create_turn_left, create_turn_right,
    create_vla_single_arm_manipulation)
from robocrew.robots.XLeRobot.servo_controls import ServoControler

main_camera = RobotCamera("/dev/camera_center")
servo = ServoControler(right_arm_wheel_usb="/dev/arm_right")
pick_green = create_vla_single_arm_manipulation(
    tool_name="Pick_green_cube",
    tool_description="把绿色方块抓起来放进盒子里",
    task_prompt="把绿色方块放进盒子里",
    server_address="192.168.110.50:8080",
    policy_name="/home/zhoulin/hu/lerobot/good/checkpoints/last/pretrained_model",
    policy_type="smolvla",
    arm_port="/dev/arm_right",
    servo_controler=servo,
    camera_config={"right_wrist": {"index_or_path": "/dev/camera_right"}},
    main_camera_object=main_camera,
    policy_device="cuda",
)
agent = LLMAgent(model="google_genai:gemini-3-flash-preview",
                 tools=[pick_green], main_camera=main_camera, servo_controler=servo)
agent.task = "等待语音指令并执行。"
agent.go()
```

注意：
- 脚本旁放 .env：GOOGLE_API_KEY=...（或换 LangChain 支持的其它模型）
- policy_name 是"服务器端"的文件系统路径（服务器加载该检查点）
- camera_config 的键名要匹配策略训练时的 observation 键（green_v3 bundle 里用的是
  right_wrist → 内部 rename 到 camera1，联调时确认）
- 客户端 lerobot 0.6.0 与服务器 0.7.x 的 gRPC 协议兼容性：联调第一步验证

## 待办（需要硬件在场）

1. 把右臂 USB + 腕部相机从工作站拔下插到 Pi
2. `~/venvs/robocrew/bin/robocrew-setup-usb-modules` 配置 udev（/dev/arm_right, /dev/camera_*）
3. 拷校准文件到 Pi（bundle 的 calibration/robots/so101_follower）
4. 配 LLM API key，跑通 policy server + agent 端到端

## 协议兼容性测试结果（2026-12-24 已验证）

Pi(lerobot 0.6.0 客户端) <-> 工作站(0.7.x policy_server) **完全兼容**：

- Ready 握手: 0.01s
- 策略指令 -> green_v3 SmolVLA 加载到 CUDA: 4.6s
- 观测发送: 0.09s
- 首个动作块: 0.5s 返回 50 个动作，shape=(6,) float32
- 测试脚本: ~/projects/test_policy_server_compat.py（不需要硬件，假观测）

### 测试中发现并解决的三处 0.6/0.7 差异（写实际客户端时注意）

1. `lerobot_features` 必须是字典格式（用 `hw_to_dataset_features` 生成），不能是 PolicyFeature 对象
2. 0.6.0 的 RemotePolicyConfig 序列化缺少 `rename_map` 字段，需手动 `cfg.rename_map = {...}` 补上
3. 观测必须是**原始逐关节格式**：`{"shoulder_pan": 0.0, ..., "camera1": np_array, "task": "..."}`
   （服务器自己拼 observation.state；图像键 = features 里相机名去掉 observation.images. 前缀）

### 预期控制回路余量

50 动作/块 @30fps = 1.67s 动作储备，端到端 0.5s ≈ 30% 预算，链路很健康。

## 分阶段联调记录（2026-12-25）

### 设备识别结果
- 右臂串口: /dev/arm_right -> ttyACM0 (1a86, 电机 1-6 + 轮子 9/10)
- 右腕相机: /dev/camera_right -> video0 (USB 1-1, uvc 重枚举后自动恢复)
- 左腕相机: /dev/camera_left -> video2 (静态，左臂无电机响应，不可用)
- 前视/头部: /dev/camera_center -> video4
- 校准: bundle 的 xlerobot_right_arm.json (6/6 关节命中), 已装 robot_arm.json + right_arm.json

### 底盘轮子问题（未解决，硬件原因）
- 双轮版：电机 9/10，速度/位置/PWM 全部试过
- 现象：任何指令下 Present_Load 饱和 ±1000，位置零变化；供电稳定 5.0V
- 结论：STS3215 在 5V 供电下带载扭矩不足，需 7.4V 电池包或充电
- 驱动脚本: /tmp/drive.py (V=5000,T=0.8 一次小步) — 修好供电后可用

### RoboCrew 0.4.0 已打补丁
- tools.py: 移除 VLA 工具内重复创建 RobotClient 的 bug（备份 .bak_20261225）
- SingleArmServo 替身类解决无 head_bus 崩溃（~/projects/robocrew_green/single_arm_servo.py）

### 待电力恢复后流程
1. python /tmp/drive.py 5000 0.8 ×N 开到桌边（视觉确认）
2. 臂姿态微调至腕部画面匹配训练分布
3. ~/projects/robocrew_green/agent_green.py 完整 agent（policy server 先启动）

## 更新（2026-12-26）：供电已修复，轮子可用

- 供电改为 12V：Present_Voltage 读出 122~123（12.2V）
- 轮子复测：速度指令 3000/1s → Present_Speed=3000，编码器 Δ≈±2000，双轮正常转动
- 新的驱动脚本（`drive/` 目录）：
  - `drive/drive2.py LSPEED RSPEED DUR STEPS [CAM] [TAG]`：差速驱动 + 每步快照（存 `/tmp/<TAG>_*.jpg`）
    正正=前进，负负=后退，一正一负=原地转；地毯上会打滑，建议 1200~2000 慢速
  - `drive/arm_step.py JOINT_ID DELTA STEPS DUR [CAM] [TAG]`：单关节增量移动 + 快照；关节号 1~6 = shoulder_pan/shoulder_lift/elbow_flex/wrist_flex/wrist_roll/gripper
  - `drive/wheel_test2.py SPEED DUR`：轮子自检
- 注意：Pi 的 `/tmp` 是 tmpfs，重启会清空 → 脚本已固化在 `~/projects/robocrew_green/drive/`
- 校准文件生效路径（两份都装）：
  `~/.cache/robocrew/calibrations/robots/so_follower/robot_arm.json` 和 `~/.cache/robocrew/calibrations/right_arm.json`
  （源文件在 `~/.cache/huggingface/lerobot/calibration/robots/so_follower/robot_arm.json`）
- RoboCrew 0.4.0 补丁：`site-packages/robocrew/robots/XLeRobot/tools.py` 删掉 VLA 工具里第二次 `RobotClient(cfg)` 创建
