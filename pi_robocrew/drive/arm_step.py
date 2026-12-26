#!/usr/bin/env python3
"""Incremental joint move with wrist camera capture.
Usage: arm_step.py JOINT_ID DELTA STEPS DUR [CAM] [TAG]
"""
import time, sys
import cv2
from scservo_sdk import PortHandler, PacketHandler, COMM_SUCCESS

PORT = '/dev/arm_right'; BAUD = 1000000
J = int(sys.argv[1]); DELTA = int(sys.argv[2])
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
DUR = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
CAM = sys.argv[5] if len(sys.argv) > 5 else '/dev/camera_right'
TAG = sys.argv[6] if len(sys.argv) > 6 else 'arm'

LIMITS = {1: (1387, 3391), 2: (888, 3243), 3: (816, 3045),
          4: (38, 2234), 5: (0, 4095), 6: (1408, 2554)}
MARGIN = 40

ph = PortHandler(PORT); pk = PacketHandler(0)
assert ph.openPort(); assert ph.setBaudRate(BAUD)

def rd2(i, a):
    v, r, e = pk.read2ByteTxRx(ph, i, a)
    return v if r == COMM_SUCCESS else None

def wr1(i, a, v): return pk.write1ByteTxRx(ph, i, a, v)[0] == COMM_SUCCESS
def wr2(i, a, v): return pk.write2ByteTxRx(ph, i, a, v)[0] == COMM_SUCCESS

cap = cv2.VideoCapture(CAM, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

def snap(tag):
    for _ in range(5):
        ok, fr = cap.read()
        if ok:
            fn = f'/tmp/{TAG}_{tag}.jpg'; cv2.imwrite(fn, fr)
            print('saved', fn); return
    print('snap fail')

# hold all arm joints
pos = {}
for i in range(1, 7):
    p = rd2(i, 56); pos[i] = p
    if p is not None:
        wr1(i, 33, 0); wr2(i, 42, p); wr1(i, 40, 1)
print('current:', pos)

lo, hi = LIMITS[J]
for s in range(STEPS):
    cur = rd2(J, 56)
    tgt = max(lo + MARGIN, min(hi - MARGIN, cur + DELTA))
    wr2(J, 42, tgt)
    time.sleep(DUR)
    now = rd2(J, 56)
    print(f'step {s}: target={tgt} now={now}')
    snap(f'{s:02d}')

snap(f'{STEPS:02d}end')
cap.release(); ph.closePort()
