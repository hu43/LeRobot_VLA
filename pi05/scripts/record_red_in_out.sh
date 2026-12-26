#!/usr/bin/env bash
# 单臂（左臂）示教采集 —— red_in_out 任务：方块放进盒子→取出→再放进→循环。
# 基于 record_single_arm.sh，仅改数据集名/任务描述/时长。
#
# 前置（只需一次）：给 leader 主臂做标定（交互式，跟着提示摆姿势）：
#   /home/zhoulin/miniconda3/envs/hupy3.12/bin/lerobot-calibrate \
#     --teleop.type=so101_leader --teleop.port=/dev/leader_arm --teleop.id=xlerobot_leader
#
# 操作键：→ 提前结束本集进入下一集；← 取消重录本集；ESC 结束并保存。
set -euo pipefail

PY=/home/zhoulin/miniconda3/envs/hupy3.12/bin/python
export PATH="/home/zhoulin/miniconda3/envs/hupy3.12/bin:$PATH"
cd /home/zhoulin/hu/lerobot

# ====== 改这里 ======
REPO_ID="hu43/red_in_out"            # 数据集名称
TASK="把红色方块放进盒子里再拿出来，循环往复"   # 训练/部署时必须与此完全一致
NUM_EPISODES=40
EPISODE_TIME_S=20                    # 一集里要做 进盒+取出 两段动作, 加长到 20s
RESET_TIME_S=3                       # 集间复位: 把方块从盒里拿出放回桌面
# ===================

"$PY" -m lerobot.scripts.lerobot_record \
  --robot.type=so101_follower \
  --robot.port=/dev/follower_arm \
  --robot.id=xlerobot_left_arm \
  --robot.cameras='{ left_wrist: {type: opencv, index_or_path: /dev/left_wrist_cam, width: 640, height: 480, fps: 30, color_mode: RGB, rotation: 0, backend: V4L2, fourcc: MJPG}}' \
  --teleop.type=so101_leader \
  --teleop.port=/dev/leader_arm \
  --teleop.id=xlerobot_leader \
  --display_data=true \
  --dataset.repo_id="$REPO_ID" \
  --dataset.single_task="$TASK" \
  --dataset.num_episodes="$NUM_EPISODES" \
  --dataset.episode_time_s="$EPISODE_TIME_S" \
  --dataset.reset_time_s="$RESET_TIME_S" \
  --dataset.push_to_hub=false
