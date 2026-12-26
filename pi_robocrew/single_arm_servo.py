class SingleArmServo:
    """只有右臂时的 ServoControler 替身。

    RoboCrew 的 VLA 工具会无条件调用头/存位相关方法（turn_head_to_vla_position 等），
    但机械臂动作实际由 lerobot RobotClient 直接写舵机，不经过 ServoControler。
    这里把库外部依赖的接口全部 no-op。
    """

    def __init__(self, arm_port: str = "/dev/arm_right"):
        self.right_arm_wheel_usb = arm_port
        self.left_arm_head_usb = None

    def set_saved_position(self, name, arm_side=None):
        pass

    def reset_head_position(self):
        pass

    def turn_head_to_vla_position(self, angle=None):
        pass

    def disconnect(self):
        pass
