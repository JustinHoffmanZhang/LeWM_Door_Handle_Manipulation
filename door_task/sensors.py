"""Sensors for the lever door task. Sampled with the post-step observations."""

from xml.etree import ElementTree as ET

import mujoco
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
        sign = getattr(gripper, "width_sign", -1)
        return np.array([left.qpos[0] + sign * right.qpos[0], left.qvel[0] + sign * right.qvel[0]])

    @sensor(modality="clock")
    def sensor_time_s(cache):
        return np.array([data.time])

    return {read.__name__: Observable(name=read.__name__, sensor=read, sampling_rate=env.control_freq)
            for read in (wrist_wrench, fingerpad_normal_force, wrist_imu, gripper_width_speed, sensor_time_s)}


def training_observation(obs):
    """Select deployment observations from a training_sensors=True environment.

    Images use top-left origin. Timestamp is metadata, proprio has 2 * arm DOF + 9 entries.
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
            if camera + "_depth_m" in obs:
                depth = obs[camera + "_depth_m"][::row_step]
                sample["depth_m" + suffix] = np.ascontiguousarray(depth)
    return sample


class WristForceLimiter:
    """Measure the last completed physics step and yield on the next OSC update.

    MuJoCo reports the parent-on-tool wrench. Positive projection on its
    gravity-compensated direction means the robot is pushing into the load.
    """

    TRIP_LIMITS = (45.0, 12.0)  # N, N·m

    def __init__(self, env):
        robot = env.robots[0]
        gripper = robot.gripper["right"]
        model, data = env.sim.model._model, env.sim.data._data
        self.model, self.data = model, data
        self.site = data.site(gripper.naming_prefix + "ft_frame")
        self.force = data.sensor(gripper.important_sensors["force_ee"]).data
        self.torque = data.sensor(gripper.important_sensors["torque_ee"]).data
        body = model.site_bodyid[self.site.id]
        self.com = data.subtree_com[body]
        self.support = -model.body_subtreemass[body] * model.opt.gravity
        self.dt = model.opt.timestep
        # Scale rotational probes by the distance from load cell to TCP.
        length = np.linalg.norm(model.body(gripper.naming_prefix + "eef").pos)
        self.probe = np.repeat([1., length], 3)
        self.indices = robot._ref_actuators_indexes_dict["right"]
        self.limits = model.actuator_ctrlrange[self.indices]
        self.ctrl = data.ctrl
        self.reset()

    def reset(self):
        self.force_world = self.torque_world = np.zeros(3)
        self.force_rate = self.force_norm = self.torque_norm = 0.0
        self.peak_force = self.peak_torque = 0.0
        self.samples = self.trips = self.interventions = 0

    def _world_wrench(self):
        rot = self.site.xmat.reshape(3, 3)
        return (rot @ self.force - self.support,
                rot @ self.torque - np.cross(self.com - self.site.xpos, self.support))

    def measure(self):
        self.force_world, self.torque_world = self._world_wrench()
        force = np.linalg.norm(self.force_world)
        self.force_rate = (force - self.force_norm) / self.dt if self.samples else 0.0
        self.force_norm = force
        self.torque_norm = np.linalg.norm(self.torque_world)
        self.peak_force = max(self.peak_force, force)
        self.peak_torque = max(self.peak_torque, self.torque_norm)
        self.samples += 1
        if force >= self.TRIP_LIMITS[0] or self.torque_norm >= self.TRIP_LIMITS[1]:
            self.trips += 1

    def _predict(self, ctrl):
        # step1 already computed positions, contacts and velocities. Evaluate
        # the acceleration sensors without integrating or advancing time.
        self.ctrl[self.indices] = np.clip(ctrl, *self.limits.T)
        mujoco.mj_forwardSkip(self.model, self.data, mujoco.mjtStage.mjSTAGE_VEL, 0)
        return np.concatenate(self._world_wrench())

    def apply(self, controller):
        # Look ahead three integration steps on rising loads only.
        predicted = self.force_norm + 0.006 * max(0.0, self.force_rate)
        ctrl = self.ctrl[self.indices]
        wrench = self._predict(ctrl)
        load = np.linalg.norm(wrench.reshape(2, 3), axis=1)
        if predicted <= 30 and self.torque_norm <= 8 and load[0] <= 32 and load[1] <= 8:
            return

        # Project the OSC wrench onto the local force / moment constraints.
        # Estimate their normals with small task-space perturbations, including
        # friction and the coupling from the grip site to the wrist sensor.
        # J^T keeps corrections in task space even for a redundant arm.
        jac_t = controller.J_full.T * self.probe
        t = np.clip((predicted - 30) / 6, 0., 1.)
        target = np.array([32. - 3. * t*t*(3 - 2*t), 8.])
        if np.all(load <= target):
            return
        self.interventions += 1
        for _ in range(4):
            index = np.argmax(load / target)
            offset = 3 * index
            part = slice(offset, offset + 3)
            response = np.array([self._predict(ctrl + delta)[part] - wrench[part]
                                 for delta in jac_t.T]).T
            # Reduce the load radially, with zero requested change in
            # tangential components. Re-evaluate as contacts can switch.
            reduction = wrench[part] * (1 - target[index] / load[index])
            correction = np.linalg.lstsq(response, reduction, rcond=1e-3)[0]
            ctrl = np.clip(ctrl - jac_t @ correction, *self.limits.T)
            wrench = self._predict(ctrl)
            load = np.linalg.norm(wrench.reshape(2, 3), axis=1)
            if np.all(load <= target + 0.1):
                return
        if np.all(load < self.TRIP_LIMITS):
            return

        # An impulse can overwhelm the projection. Prefer the first blend
        # meeting the target, else minimize the worst fraction of a trip limit.
        # Only measure() counts trips, after integration.
        compensation = controller.torque_compensation
        best_ctrl, best_score = compensation, np.inf
        for alpha in (0.5, 0.25, 0.0):
            candidate = alpha * ctrl + (1 - alpha) * compensation
            wrench = self._predict(candidate)
            load = np.linalg.norm(wrench.reshape(2, 3), axis=1)
            if np.all(load <= target + 0.1):
                return  # _predict installed the clipped candidate.
            score = np.max(load / self.TRIP_LIMITS)
            if score <= best_score:
                best_ctrl, best_score = candidate, score
        self.ctrl[self.indices] = np.clip(best_ctrl, *self.limits.T)
