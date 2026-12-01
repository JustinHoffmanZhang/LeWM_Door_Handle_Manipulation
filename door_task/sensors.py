"""Sensors for the Panda door task. Sampled with the post-step observations."""

from xml.etree import ElementTree as ET

import numpy as np
from robosuite import macros
from robosuite.utils.observables import Observable, sensor


CAMERAS = ("agentview", "robot0_eye_in_hand")
PROPRIO_KEYS = ("robot0_joint_pos", "robot0_joint_vel", "robot0_eef_pos",
                "robot0_eef_quat_site", "gripper_width_speed")


def install_sensors(model, gripper):
    """Add passive touch volumes coincident with the two existing pad geoms."""
    for side in ("left", "right"):
        geom_name, = gripper.important_geoms[side + "_fingerpad"]
        body = model.worldbody.find(f".//geom[@name='{geom_name}']/..")
        geom = body.find(f"geom[@name='{geom_name}']")
        name = side + "_pad_touch"
        shape = {key: geom.attrib[key] for key in ("type", "size", "pos", "quat")}
        ET.SubElement(body, "site", name=name, rgba="0 0 0 0", **shape)
        ET.SubElement(model.sensor, "touch", name=name, site=name)
    for kind in ("accelerometer", "gyro"):
        ET.SubElement(model.sensor, kind, name="wrist_" + kind,
                      site=gripper.naming_prefix + "ft_frame")


def robot_observables(env):
    robot = env.robots[0]
    gripper = robot.gripper["right"]
    data = env.sim.data._data

    @sensor(modality="manipulation")
    def wrist_wrench(cache):
        return np.concatenate((robot.ee_force["right"], robot.ee_torque["right"]))

    @sensor(modality="manipulation")
    def fingerpad_normal_force(cache):
        return np.array([data.sensor(name).data[0] for name in ("left_pad_touch", "right_pad_touch")])

    @sensor(modality="manipulation")
    def wrist_imu(cache):
        return np.concatenate((data.sensor("wrist_accelerometer").data, data.sensor("wrist_gyro").data))

    @sensor(modality="manipulation")
    def gripper_width_speed(cache):
        left, right = (data.joint(joint) for joint in gripper.joints)
        return np.array([left.qpos[0] - right.qpos[0], left.qvel[0] - right.qvel[0]])

    @sensor(modality="clock")
    def sensor_time_s(cache):
        return np.array([data.time])

    return {read.__name__: Observable(name=read.__name__, sensor=read, sampling_rate=env.control_freq)
            for read in (wrist_wrench, fingerpad_normal_force, wrist_imu, gripper_width_speed, sensor_time_s)}


def training_observation(obs):
    """Select deployment observations from a training_sensors=True environment.

    Images use top-left origin. Timestamp is metadata, proprio is a 23-vector.
    Actions are supplied separately by the caller and correspond to obs -> next_obs.
    """
    sample = {"time_s": float(obs["sensor_time_s"]),
              "proprio": np.concatenate([obs[key] for key in PROPRIO_KEYS]).astype(np.float32)}
    for key in ("wrist_wrench", "fingerpad_normal_force", "wrist_imu"):
        sample[key] = np.asarray(obs[key], dtype=np.float32)
    row_step = -1 if macros.IMAGE_CONVENTION == "opengl" else 1
    for camera, suffix in zip(CAMERAS, ("", "_wrist")):
        if camera + "_image" in obs:
            sample["pixels" + suffix] = np.ascontiguousarray(obs[camera + "_image"][::row_step])
            sample["depth_m" + suffix] = np.ascontiguousarray(obs[camera + "_depth_m"][::row_step])
    return sample
