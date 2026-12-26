#!/usr/bin/env python3
"""Drive per-wheel pulses with snapshots. Usage: drive2.py LSPEED RSPEED DUR STEPS [CAM] [TAG]"""
import time, sys
import cv2
from scservo_sdk import PortHandler, PacketHandler, COMM_SUCCESS

PORT = '/dev/arm_right'
BAUD = 1000000
L = int(sys.argv[1]) if len(sys.argv) > 1 else 0
R = int(sys.argv[2]) if len(sys.argv) > 2 else 0
DUR = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else 1
CAM = sys.argv[5] if len(sys.argv) > 5 else '/dev/camera_center'
TAG = sys.argv[6] if len(sys.argv) > 6 else 'd'

ph = PortHandler(PORT)
pk = PacketHandler(0)
assert ph.openPort(), 'OPEN_FAIL'
assert ph.setBaudRate(BAUD), 'BAUD_FAIL'

def rd2(i, a):
    v, r, e = pk.read2ByteTxRx(ph, i, a)
    return v if r == COMM_SUCCESS else None

def wr1(i, a, v):
    return pk.write1ByteTxRx(ph, i, a, v)[0] == COMM_SUCCESS

def wr2(i, a, v):
    return pk.write2ByteTxRx(ph, i, a, v)[0] == COMM_SUCCESS

for i in range(1, 7):
    p = rd2(i, 56)
    if p is not None:
        wr1(i, 33, 0)
        wr2(i, 42, p)
        wr1(i, 40, 1)
print('arm holding pose')

cap = cv2.VideoCapture(CAM, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

def snap(tag):
    for _ in range(5):
        ok, frame = cap.read()
        if ok:
            fn = f'/tmp/{TAG}_{tag}.jpg'
            cv2.imwrite(fn, frame)
            print('saved', fn)
            return
    print('snap fail', tag)

for i in (9, 10):
    wr1(i, 33, 1)
    time.sleep(0.05)
    wr1(i, 40, 1)

for s in range(STEPS):
    snap(f'{s:02d}')
    wr2(9, 46, L)
    wr2(10, 46, R)
    time.sleep(DUR)
    wr2(9, 46, 0)
    wr2(10, 46, 0)
    time.sleep(0.25)
    print(f'step {s} done')

snap(f'{STEPS:02d}end')
for i in (9, 10):
    wr2(i, 46, 0)
    time.sleep(0.05)
    wr1(i, 40, 0)
    wr1(i, 33, 0)
cap.release()
print('volt:', {i: pk.read1ByteTxRx(ph, i, 62)[0] for i in (9, 10)})
ph.closePort()
