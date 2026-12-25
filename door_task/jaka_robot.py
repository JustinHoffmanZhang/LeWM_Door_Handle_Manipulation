"""JAKA Zu 5 and PGI-140-80 models for robosuite 1.5."""
from pathlib import Path

import numpy as np
from robosuite.models.grippers import GRIPPER_MAPPING, GripperModel
from robosuite.models.robots.manipulators.manipulator_model import ManipulatorModel
from robosuite.models.robots.robot_model import REGISTERED_ROBOTS
from robosuite.robots import FixedBaseRobot, ROBOT_CLASS_MAPPING

_ASSETS = Path(__file__).parent / "assets"
JAKA_TOOL_MASS_KG = 1.0 + 2 * 0.08
# Flange frame, metres and MuJoCo wxyz quaternion.
JAKA_TCP_OFFSET_M = 0.160
JAKA_WRIST_CAM_POS_M = (0.0, 0.107, 0.028)
JAKA_WRIST_CAM_QUAT = (0.0, 0.0, 0.98641836, 0.16425233)
JAKA_HINGE_BASE_POS = np.array([0.335, 0.29, 0.0])
JAKA_WRIST_GAZE_QPOS_RIGHT = np.array([
    0.5055797, 2.1151856, 1.5321951, 0.3964334, -0.7289586, -2.3275081,
])


class JakaZu5(ManipulatorModel):
    arms = ["right"]
    arm_type = "single"
    default_gripper = {"right": "PGI14080Gripper"}
    default_controller_config = {"right": "default_ur5e"}
    default_base = "RethinkMount"
    base_xpos_offset = {"table": lambda length: (-0.16 - length / 2, 0, 0),
                        "empty": (-0.6, 0, 0), "bins": (-0.5, -0.1, 0)}
    top_offset = np.array([0, 0, 1.0])
    _horizontal_radius = 0.8

    def __init__(self, idn=0):
        super().__init__(str(_ASSETS / "jaka_zu5" / "robot.xml"), idn=idn)

    @property
    def init_qpos(self):
        return JAKA_WRIST_GAZE_QPOS_RIGHT.copy()

    def add_gripper(self, gripper, arm_name=None):
        # Keep robosuite's robot camera namespace even on a removable bracket.
        camera = gripper.worldbody.find(f".//camera[@name='{gripper.naming_prefix}eye_in_hand']")
        if camera is not None:
            camera.set("name", self.naming_prefix + "eye_in_hand")
        super().add_gripper(gripper, arm_name)


class PGI14080Gripper(GripperModel):
    """Mirrored slide axes, positive displacement opens each jaw."""
    speed = 0.2
    dof = 1
    width_sign = 1

    def __init__(self, idn=0):
        super().__init__(str(_ASSETS / "grippers" / "pgi_140_80.xml"), idn=idn)

    @property
    def init_qpos(self):
        return np.full(2, 0.04)

    def format_action(self, action):
        if len(action) != 1:
            raise ValueError("Expected a single PGI open/close command")
        self.current_action = np.clip(self.current_action - self.speed * np.sign(action[0]), -1, 1)
        return np.repeat(self.current_action, 2)

    @property
    def _important_geoms(self):
        return {
            "left_finger": ["finger1_collision", "finger1_pad_collision"],
            "right_finger": ["finger2_collision", "finger2_pad_collision"],
            "left_fingerpad": ["finger1_pad_collision"],
            "right_fingerpad": ["finger2_pad_collision"],
        }


REGISTERED_ROBOTS["JakaZu5"] = JakaZu5
ROBOT_CLASS_MAPPING["JakaZu5"] = FixedBaseRobot
# ALL_GRIPPERS is the live keys view of this mapping.
GRIPPER_MAPPING["PGI14080Gripper"] = PGI14080Gripper
