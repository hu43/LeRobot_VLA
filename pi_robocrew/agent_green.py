#!/usr/bin/env python3
"""RoboCrew LLM Agent 单臂演示：LLM -> VLA 工具 -> SmolVLA 策略服务器 -> 右臂

用法:
  ~/venvs/robocrew/bin/python agent_green.py            # LLM 调度
  ~/venvs/robocrew/bin/python agent_green.py --direct   # 跳过 LLM 直接调 VLA（调试用）
"""
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv("/home/pi/.env")

sys.path.insert(0, str(Path(__file__).parent))
from single_arm_servo import SingleArmServo

from robocrew.robots.XLeRobot.camera import RobotCamera
from robocrew.robots.XLeRobot.tools import create_vla_single_arm_manipulation
from robocrew.core.LLMAgent import LLMAgent
from robocrew.core.tools import finish_task

SERVER = "192.168.110.50:8080"
CKPT = "/home/zhoulin/hu/lerobot/good/checkpoints/last/pretrained_model"
TASK = "把绿色方块放进盒子里"

main_camera = RobotCamera("/dev/camera_center")   # 头部相机：给 LLM 看全局
servo = SingleArmServo("/dev/arm_right")

pick_green = create_vla_single_arm_manipulation(
    tool_name="pick_green_cube",
    tool_description="用右臂把桌上的绿色方块抓起来、放进盒子。绿色方块在桌前方的深色垫子上。",
    task_prompt=TASK,
    server_address=SERVER,
    policy_name=CKPT,
    policy_type="smolvla",
    arm_port="/dev/arm_right",
    servo_controler=servo,
    camera_config={"camera1": {"index_or_path": "/dev/camera_right", "width": 640, "height": 480, "fps": 30}},
    main_camera_object=main_camera,
    execution_time=30,
    policy_device="cuda",
    fps=30,
    actions_per_chunk=50,
    load_on_startup=False,
)

if "--direct" in sys.argv:
    print("[direct] 直接调用 VLA 工具，跳过 LLM", flush=True)
    result = pick_green.invoke({})
    print("[direct] 工具返回:", result, flush=True)
    sys.exit(0)

agent = LLMAgent(
    model="openai:deveco/DeepSeek-V4.1-Flash-1017",
    tools=[pick_green, finish_task],
    main_camera=main_camera,
    servo_controler=servo,
    history_len=8,
)
agent.task = TASK
agent.go()
