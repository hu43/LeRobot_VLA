#!/usr/bin/env python3
import time, sys
from scservo_sdk import PortHandler, PacketHandler, COMM_SUCCESS

PORT = '/dev/arm_right'
BAUD = 1000000

ph = PortHandler(PORT)
pk = PacketHandler(0)
if not ph.openPort():
    sys.exit('OPEN_FAIL')
if not ph.setBaudRate(BAUD):
    sys.exit('BAUD_FAIL')

def rd1(i, a):
    v, r, e = pk.read1ByteTxRx(ph, i, a)
    return v if r == COMM_SUCCESS else None

def rd2(i, a):
    v, r, e = pk.read2ByteTxRx(ph, i, a)
    return v if r == COMM_SUCCESS else None

def wr1(i, a, v):
    r, e = pk.write1ByteTxRx(ph, i, a, v)
    return r == COMM_SUCCESS

def wr2(i, a, v):
    r, e = pk.write2ByteTxRx(ph, i, a, v)
    return r == COMM_SUCCESS

ids = (9, 10)
for i in ids:
    m, r, e = pk.ping(ph, i)
    print(f'id{i}: ping model={m} comm={r}')

# snapshots before
volt = {i: rd1(i, 62) for i in ids}
mode = {i: rd1(i, 33) for i in ids}
torq = {i: rd1(i, 40) for i in ids}
pos0 = {i: rd2(i, 56) for i in ids}
print('volt(0.1V):', volt, ' mode:', mode, ' torque:', torq, ' pos:', pos0)

SPEED = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
DUR = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0

for i in ids:
    wr1(i, 33, 1)   # velocity mode
    time.sleep(0.05)
    wr1(i, 40, 1)   # torque enable

for i in ids:
    wr2(i, 46, SPEED)  # goal velocity

t0 = time.time()
time.sleep(DUR)
spd = {i: rd2(i, 58) for i in ids}
load = {i: rd2(i, 60) for i in ids}
pos1 = {i: rd2(i, 56) for i in ids}
v2 = {i: rd1(i, 62) for i in ids}

for i in ids:
    wr2(i, 46, 0)
    time.sleep(0.05)
    wr1(i, 40, 0)   # torque off
    wr1(i, 33, 0)   # back to position mode

print(f'cmd speed={SPEED} dur={DUR}s')
print('present_speed:', spd)
print('present_load:', load)
print('volt_after(0.1V):', v2)
if None not in pos0.values() and None not in pos1.values():
    print('pos_delta:', {i: pos1[i] - pos0[i] for i in ids})
else:
    print('pos_delta: READ_FAIL')
print('elapsed:', round(time.time() - t0, 3))
ph.closePort()
