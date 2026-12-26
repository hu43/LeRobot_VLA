#!/usr/bin/env bash
# 单臂（左臂）示教采集 —— 参考子豪兄教程流程，适配本机设备名。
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
REPO_ID="hu43/red_in_box"          # 数据集名称
TASK="把红色方块放进盒子里"          # 训练时必须与这里完全一致
NUM_EPISODES=40
EPISODE_TIME_S=10
RESET_TIME_S=2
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
