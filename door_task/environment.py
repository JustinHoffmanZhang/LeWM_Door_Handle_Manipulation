"""A fixed, reproducible door task built on robosuite 1.5.2 / MuJoCo 3.3.0."""

from dataclasses import replace
import os
from pathlib import Path

import mujoco
import numpy as np
from robosuite import macros
from robosuite.controllers import load_composite_controller_config
from robosuite.environments.manipulation.door import Door
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import DoorObject, MujocoXMLObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.camera_utils import get_real_depth_map
from robosuite.utils.observables import Observable, sensor
from robosuite.utils.placement_samplers import UniformRandomSampler


from door_scenes import SCENES
from .sensors import CAMERAS, WristForceLimiter, install_sensors, robot_observables, training_observation

TASK_STATE_FIELDS = (
    "door_angle", "door_velocity", "handle_angle", "handle_velocity",
    "left_finger_contacts", "right_finger_contacts", "latch_frame_contacts",
    "latch_normal_force", "handle_turned", "door_released", "door_moving", "success",
    "bolt_retraction_m",
)


HANDLE_PRESSED_RAD = 0.53
WRIST_GAZE_QPOS = {
    "left": (0.6004, 0.4507, -0.2592, -1.8877, -0.9260, 1.6882, 1.5629),
    "right_hinge": (-0.6004, 0.4507, 0.2592, -1.8877, 0.9260, 1.6882, 0.0087),
    "right": (-0.3519, -0.4585, -0.2079, -2.8065, -1.5836, 2.2372, 1.4051),
}


def camera_observation(obs):
    """Read telemetry and the active cameras, with optional metric depth."""
    if CAMERAS[1] + "_depth_m" in obs:
        return training_observation(obs)
    # The original two-camera training adapter expects depth for every RGB frame.
    images = {name + "_image": key for name, key in zip(CAMERAS, ("pixels", "pixels_wrist"))}
    sample = training_observation({k: v for k, v in obs.items() if k not in images})
    row_step = -1 if macros.IMAGE_CONVENTION == "opengl" else 1
    for name, key in images.items():
        if name in obs:
            sample[key] = np.ascontiguousarray(obs[name][::row_step])
    return sample


# Existing wrist-only collectors import this name.
wrist_rgb_observation = camera_observation


class LeverDoorObject(DoorObject):
    def __init__(self, name="Door", scene=None, door_hand="left"):
        self.scene = scene
        self.door_hand = door_hand
        # Reuse DoorObject's named-site interface with our project-owned MJCF.
        MujocoXMLObject.__init__(
            self, str(Path(__file__).parent / "assets" / "lever_door.xml"),
            name=name, joints=None, obj_type="all", duplicate_collision_geoms=True,
        )
        self.door_body = self.naming_prefix + "door"
        self.frame_body = self.naming_prefix + "frame"
        self.latch_body = self.naming_prefix + "latch"
        self.hinge_joint = self.naming_prefix + "hinge"
        self.lock = True


    def _get_object_subtree(self):
        def node(tag, name):
            return self.worldbody.find(f".//{tag}[@name='{name}']")

        scene = self.scene
        if scene is not None:
            def offset_z(element, attr, delta):
                values = list(map(float, element.get(attr).split()))
                for i in range(2, len(values), 3):
                    values[i] += delta
                element.set(attr, " ".join(f"{v:.8g}" for v in values))

            dz = scene.height_offset
            for name in ("latch", "bolt"):
                offset_z(node("body", name), "pos", dz)
            offset_z(node("geom", "strike"), "pos", dz)
            for name in ("rose", "inside_rose"):
                offset_z(node("geom", name), "fromto", dz)
            # Move the keeper opening with the bolt, retaining both outer jamb ends.
            for name, sign in (("jamb_upper", -1), ("jamb_lower", 1)):
                offset_z(node("geom", name), "pos", dz/2)
                offset_z(node("geom", name), "size", sign*dz/2)
            for name, y in (("handle", -.079), ("inside_lever", .079)):
                node("geom", name).set("fromto", f"0 {y} 0 {scene.lever_length} {y} 0")
            node("site", "handle").set("pos", f"{scene.lever_length-.025} -.079 0")
            node("joint", "latch_joint").set("stiffness", str(scene.spring))
            node("joint", "hinge").set("frictionloss", str(scene.hinge_friction))
            self.tendon.find(".//joint[@joint='latch_joint']").set("coef", str(-scene.follower))
            node("geom", "panel").set("rgba", scene.panel_rgb + " 1")
        if self.door_hand == "right":
            def mirror_x(element, attr, offset=0.0):
                values = list(map(float, element.get(attr).split()))
                for i in range(0, len(values), 3):
                    values[i] = offset - values[i]
                element.set(attr, " ".join(f"{v:.8g}" for v in values))

            # Reflect the frame at x=0.30 m, the origin of the door body.
            for name in ("r_frame", "l_frame", "jamb_upper", "jamb_lower", "strike",
                         "hinge_upper", "hinge_lower"):
                mirror_x(node("geom", name), "pos", offset=0.60)
            inertial = node("body", "door").find("inertial")
            mirror_x(inertial, "pos")
            w, x, y, z = map(float, inertial.get("quat").split())
            inertial.set("quat", f"{w} {x} {-y} {-z}")
            mirror_x(node("joint", "hinge"), "pos")
            for name in ("latch", "bolt"):
                mirror_x(node("body", name), "pos")
            for name in ("rose", "inside_rose", "handle", "handle_base",
                         "inside_neck", "inside_lever"):
                mirror_x(node("geom", name), "fromto")
            mirror_x(node("site", "handle"), "pos")
            # MuJoCo builds the convex hull from the bolt nose vertices.
            mirror_x(self.asset.find("mesh[@name='bolt_nose']"), "vertex")
            for name, axis in (("hinge", "0 0 -1"), ("latch_joint", "0 -1 0"),
                               ("bolt_slide", "-1 0 0")):
                node("joint", name).set("axis", axis)
        return super()._get_object_subtree()


class DoorHandleEnv(Door):
    """Seven-dimensional OSC action on a passive spindle and sliding latch.

    Contact-end is an observed event, not an oracle for unlocking. The
    door_released flag means the door has passed the latch's closed-door stop.
    """

    def __init__(self, *, camera_obs=False, training_sensors=False, seed=0, horizon=1000,
                 randomize_placement=False, success_angle=np.pi / 3,
                 success_hold_seconds=0.25, scene=None, handle_height_offset=None,
                 door_hand="left", wrist_gaze_init=False, wrist_only=False, camera_depths=None,
                 right_base_layout: str = "legacy", compliant_osc: bool = False,
                 robot: str = "Panda", inner_force_limit: bool = False):
        if robot not in ("Panda", "JakaZu5"):
            raise ValueError(f"Unknown robot: {robot}")
        self.robot_name = robot
        self.inner_force_limit = inner_force_limit or compliant_osc
        if robot == "JakaZu5":
            from . import jaka_robot  # Register before robosuite constructs the robot.

        if door_hand not in ("left", "right"):
            raise ValueError(f"Unknown door hand: {door_hand}")
        self.door_hand = door_hand
        if right_base_layout not in ("legacy", "hinge_side"):
            raise ValueError(f"Unknown right base layout: {right_base_layout}")
        if robot == "JakaZu5" and door_hand == "right":
            right_base_layout = "hinge_side"
        self.right_base_layout = right_base_layout
        self.compliant_osc = compliant_osc
        self.wrist_gaze_init = wrist_gaze_init
        if scene is not None and scene not in SCENES:
            raise ValueError(f"Unknown door scene: {scene}")
        self.scene_config = SCENES.get(scene)
        if handle_height_offset is not None:
            self.scene_config = replace(self.scene_config, height_offset=handle_height_offset)
        if not 0.05 < success_angle < np.pi / 2:
            raise ValueError("success_angle must be between 0.05 and pi/2 radians")
        if horizon < 1 or success_hold_seconds <= 0:
            raise ValueError("horizon and success_hold_seconds must be positive")
        self.training_sensors = training_sensors
        self._wrist_only_camera = wrist_only and camera_obs
        camera_names = [CAMERAS[1]] if self._wrist_only_camera else (
            list(CAMERAS) if training_sensors and camera_obs else "agentview"
        )
        if camera_depths is None:
            camera_depths = training_sensors
        self.randomize_placement = randomize_placement
        self.success_angle = float(success_angle)
        self.success_hold_steps = max(1, int(np.ceil(success_hold_seconds * 20)))
        self._goal_steps = 0
        self._succeeded = False
        self._previous_state = None
        self._contact_flags = None
        self._physics_events = []
        config = load_composite_controller_config(robot="UR5e" if robot == "JakaZu5" else "Panda")
        if robot == "JakaZu5":
            config["body_parts"]["right"]["uncouple_pos_ori"] = False
        # Specify the coordinate frame instead of relying on version defaults.
        config["body_parts"]["right"]["input_ref_frame"] = "world"
        if compliant_osc:
            config["body_parts"]["right"].update(kp=75, damping_ratio=1.2)
        super().__init__(
            robots=robot, controller_configs=config, initialization_noise=None,
            use_latch=True, use_object_obs=True, use_camera_obs=camera_obs,
            has_renderer=False, has_offscreen_renderer=camera_obs,
            camera_names=camera_names, camera_depths=camera_obs and camera_depths,
            camera_heights=256, camera_widths=256,
            control_freq=20, horizon=horizon, reward_shaping=True,
            hard_reset=False, seed=seed,
        )

    def _load_model(self):
        ManipulationEnv._load_model(self)
        arm = self.robots[0]
        hinge_side = self.door_hand == "right" and self.right_base_layout == "hinge_side"
        if self.wrist_gaze_init and self.robot_name == "Panda":
            arm.init_qpos = WRIST_GAZE_QPOS["right_hinge" if hinge_side else self.door_hand]
        robot = arm.robot_model
        table_base = robot.base_xpos_offset["table"](self.table_full_size[0])
        # Leave elbow clearance while following the lowered lever around the hinge.
        right = self.door_hand == "right"
        base_offset = [-0.02, 0.25, 0.0] if right else [-0.14, -0.15, 0.0]
        if self.robot_name == "JakaZu5":
            from .jaka_robot import JAKA_HINGE_BASE_POS, JAKA_WRIST_GAZE_QPOS_RIGHT
            base = JAKA_HINGE_BASE_POS.copy()
            gaze = JAKA_WRIST_GAZE_QPOS_RIGHT.copy()
            if not right:
                # Reflect the pedestal and solve the opposite elbow branch.
                base[0] = 2 * self.table_offset[0] - base[0]
                gaze = np.array([-0.505580, 1.026406, -1.532197, 2.745162, 0.728959, 2.327508])
            robot.set_base_xpos(base)
            arm.init_qpos = gaze
        elif hinge_side:
            robot.set_base_xpos(np.array([0.300, -0.150, table_base[2]]))
            robot.set_base_ori(np.array([0.0, 0.0, np.pi]))
        else:
            robot.set_base_xpos(np.asarray(table_base) + base_offset)
        arena = TableArena(table_full_size=self.table_full_size, table_offset=self.table_offset)
        arena.set_origin([0, 0, 0])
        # Keep the complete robot, door, and handle in the dataset camera.
        camera_pos = np.array([1.2, 0.9, 1.8])
        camera_target = [-0.37, -0.15, 1.0] if right else [-0.25, -0.15, 1.0]
        if hinge_side:
            camera_pos = np.array([-1.6, 0.9, 1.8])
            camera_target = [-0.15, -0.15, 1.0]
        if self.robot_name == "JakaZu5":
            camera_pos = np.array([-1.18, 1.12, 1.36])
            camera_target = [0.00, 0.00, 1.16]
            if not right:
                camera_pos[0] = 2 * self.table_offset[0] - camera_pos[0]
                camera_target[0] = 2 * self.table_offset[0]
        camera_z = camera_pos - camera_target
        camera_z /= np.linalg.norm(camera_z)
        camera_x = np.cross([0, 0, 1], camera_z)
        camera_x /= np.linalg.norm(camera_x)
        camera_y = np.cross(camera_z, camera_x)
        camera_quat = np.empty(4)
        mujoco.mju_mat2Quat(camera_quat, np.column_stack((camera_x, camera_y, camera_z)).ravel())
        arena.set_camera("agentview", pos=camera_pos, quat=camera_quat)
        self.door = LeverDoorObject(scene=self.scene_config, door_hand=self.door_hand)
        self.placement_initializer = UniformRandomSampler(
            name="DoorPlacement", mujoco_objects=self.door,
            x_range=[0.07, 0.09] if self.randomize_placement else [0.08, 0.08],
            y_range=[-0.01, 0.01] if self.randomize_placement else [0, 0],
            rotation=(-np.pi / 2 - 0.15, -np.pi / 2 + 0.15)
            if self.randomize_placement else -np.pi / 2,
            rotation_axis="z", ensure_object_boundary_in_range=False,
            ensure_valid_placement=True, reference_pos=self.table_offset, rng=self.rng,
        )
        self.model = ManipulationTask(arena, [robot], self.door)

        # robosuite merges object bodies and assets, but omits object tendons.
        self.model.tendon.extend(self.door.tendon)
        if self.training_sensors:
            install_sensors(self.model, self.robots[0].gripper["right"])

    def _initialize_sim(self, xml_string=None):
        super()._initialize_sim(xml_string)
        if self._wrist_only_camera:
            # Match the framebuffer to the camera resolution without changing sampling.
            viewport = self.sim.model.vis.global_
            viewport.offwidth = self.camera_widths[0]
            viewport.offheight = self.camera_heights[0]

    def _setup_references(self):
        super()._setup_references()
        model = self.sim.model
        self.hinge_dof = model.get_joint_qvel_addr(self.door.joints[0])
        self.handle_dof = model.get_joint_qvel_addr(self.door.joints[1])
        self.bolt_qpos_addr = model.get_joint_qpos_addr(self.door.naming_prefix + "bolt_slide")
        ids = lambda names: {model.geom_name2id(name) for name in names}
        prefix = self.door.naming_prefix
        self._handle_geoms = ids([prefix + "handle", prefix + "handle_base"])
        self._latch_geoms = ids([prefix + "latch_tip"])
        self._frame_geoms = ids([prefix + "l_frame", prefix + "r_frame", prefix + "strike", prefix + "jamb_upper", prefix + "jamb_lower", prefix + "top_frame"])
        gripper = self.robots[0].gripper["right"]
        self.force_limiter = WristForceLimiter(self) if self.inner_force_limit else None
        self._left_geoms = ids(gripper.important_geoms["left_finger"])
        self._right_geoms = ids(gripper.important_geoms["right_finger"])

    def _reset_internal(self):
        # robosuite 1.5.2 tries int("") during EGL initialization with CUDA hidden.
        default_egl = (self.has_offscreen_renderer and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
                       and "MUJOCO_EGL_DEVICE_ID" not in os.environ)
        if default_egl:
            os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
        try:
            super()._reset_internal()
        finally:
            if default_egl:
                del os.environ["MUJOCO_EGL_DEVICE_ID"]
        self._goal_steps = 0
        self._succeeded = False
        self._previous_state = None
        self._contact_flags = None
        self._physics_events = []
        if self.robot_name == "JakaZu5":
            # Match the open slide positions after robosuite zeros command history.
            self.robots[0].gripper["right"].current_action.fill(1.0)
        if self.force_limiter:
            self.force_limiter.reset()

    def reset(self):
        obs = super().reset()
        self._previous_state = self.get_task_state()
        self._record_contact_events()
        return obs

    def _setup_observables(self):
        observables = super()._setup_observables()

        @sensor(modality="task")
        def task_state(obs_cache):
            state = self.get_task_state()
            return np.array([state[key] for key in TASK_STATE_FIELDS], dtype=np.float64)

        observables["task_state"] = Observable(
            name="task_state", sensor=task_state, sampling_rate=self.control_freq,
        )
        if self.training_sensors:
            observables.update(robot_observables(self))
        return observables

    def _create_camera_sensors(self, cam_name, cam_w, cam_h, cam_d, cam_segs, modality="image"):
        readers, names = super()._create_camera_sensors(cam_name, cam_w, cam_h, cam_d, cam_segs, modality)
        if self.training_sensors and cam_d:
            index = names.index(cam_name + "_depth")
            read_buffer = readers[index]

            @sensor(modality=modality)
            def depth_m(cache):
                depth = get_real_depth_map(self.sim, read_buffer(cache)).astype(np.float32)
                # Keep the existing dual-camera Panda schema.
                native = self._wrist_only_camera or (self.robot_name == "JakaZu5" and cam_name == CAMERAS[1])
                return depth.squeeze(-1) if native and depth.ndim == 3 else depth

            readers[index] = depth_m
            names[index] = cam_name + "_depth_m"
        return readers, names

    def _update_observables(self, force=False):
        # step2 has populated the force sensors. A forced observation after
        # forward() is not another 2 ms sample.
        if not force and self.force_limiter:
            self.force_limiter.measure()
        if force or not self._wrist_only_camera:
            return super()._update_observables(force=force)
        # The reset and post-step updates render the final observation already.
        for observable in self._observables.values():
            if observable.modality != "image":
                observable.update(timestep=self.model_timestep, obs_cache=self._obs_cache)

    def _contact_state(self, include_forces=True):
        data = self.sim.data
        state = {
            "left_finger_contacts": 0, "right_finger_contacts": 0,
            "latch_frame_contacts": 0, "latch_normal_force": 0.0,
        }
        force = np.zeros(6)
        for index, contact in enumerate(data.contact[:data.ncon]):
            if contact.efc_address < 0:
                continue
            a, b = int(contact.geom1), int(contact.geom2)

            def between(first, second):
                return (a in first and b in second) or (b in first and a in second)

            for name, geoms in (("left_finger_contacts", self._left_geoms),
                                ("right_finger_contacts", self._right_geoms)):
                if between(geoms, self._handle_geoms):
                    state[name] += 1
            if between(self._latch_geoms, self._frame_geoms):
                state["latch_frame_contacts"] += 1
                if include_forces:
                    mujoco.mj_contactForce(self.sim.model._model, data._data, index, force)
                    state["latch_normal_force"] += max(0.0, float(force[0]))
        return state

    def _record_contact_events(self):
        state = self._contact_state(include_forces=False)
        flags = {key: bool(state[key]) for key in (
            "left_finger_contacts", "right_finger_contacts", "latch_frame_contacts",
        )}
        if self._contact_flags is not None:
            for key, active in flags.items():
                if active != self._contact_flags[key]:
                    self._physics_events.append({
                        "time": float(self.sim.data.time), "contact": key,
                        "event": "started" if active else "ended",
                    })
        self._contact_flags = flags

    def _pre_action(self, action, policy_step=False):
        if policy_step:
            self._physics_events = []
        # robosuite calls this after collision detection at every 0.002 s step.
        self._record_contact_events()
        if policy_step and self.force_limiter and self.robot_name == "JakaZu5" and (
                self._contact_flags["left_finger_contacts"] or self._contact_flags["right_finger_contacts"]):
            # A large commanded rotation can build up angular momentum before
            # the wrist registers load. Restrict angular lead while grasping.
            action = action.copy()
            action[3:6] /= max(1., np.linalg.norm(action[3:6]) / 0.40)
        super()._pre_action(action, policy_step=policy_step)
        if self.force_limiter:
            self.force_limiter.apply(self.robots[0].part_controllers["right"])

    def get_task_state(self):
        """Ground truth diagnostics at the current physics time, in SI units."""
        data = self.sim.data
        state = {
            "time": float(data.time),
            "door_angle": float(data.qpos[self.hinge_qpos_addr]),
            "door_velocity": float(data.qvel[self.hinge_dof]),
            "handle_angle": float(data.qpos[self.handle_qpos_addr]),
            "handle_velocity": float(data.qvel[self.handle_dof]),
            "bolt_retraction_m": float(data.qpos[self.bolt_qpos_addr]),
            **self._contact_state(),
        }
        state.update(
            handle_turned=state["handle_angle"] >= HANDLE_PRESSED_RAD,
            door_released=state["door_angle"] > 0.05,
            door_moving=state["door_angle"] > 0.04 and abs(state["door_velocity"]) > 0.02,
            success=self._succeeded,
        )
        return state

    def _post_action(self, action):
        # Refresh contacts / sensors after the final integration substep.
        self.sim.forward()
        self._record_contact_events()
        state = self.get_task_state()
        self._goal_steps = self._goal_steps + 1 if state["door_angle"] >= self.success_angle else 0
        self._succeeded |= self._goal_steps >= self.success_hold_steps
        state["success"] = self._succeeded
        previous = self._previous_state or state
        events = []
        for key in ("handle_turned", "door_released", "door_moving", "success"):
            if state[key] and not previous[key]:
                events.append("door_motion_started" if key == "door_moving" else key)
        for key, label in (("latch_frame_contacts", "latch_contact"),
                           ("left_finger_contacts", "left_contact"),
                           ("right_finger_contacts", "right_contact")):
            if bool(state[key]) != bool(previous[key]):
                events.append(label + ("_started" if state[key] else "_ended"))
        self._previous_state = state.copy()
        reward, done, info = super()._post_action(action)
        self._update_observables(force=True)
        info.update(task_state=state, events=events, physics_events=list(self._physics_events),
                    success=self._succeeded)
        return reward, done, info

    def _check_success(self):
        return self._succeeded

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        low, high = self.action_spec
        if action.shape != low.shape or not np.isfinite(action).all():
            raise ValueError(f"Expected a finite action of shape {low.shape}")
        if np.any(action < low) or np.any(action > high):
            raise ValueError("Action must be within env.action_spec (normally [-1, 1])")
        result = super().step(action)
        if not np.isfinite(self.sim.data.qpos).all() or not np.isfinite(self.sim.data.qvel).all():
            raise RuntimeError("Non-finite simulation state")
        return result


def make_env(*, right_base_layout: str = "legacy", compliant_osc: bool = False,
             robot: str = "Panda", inner_force_limit: bool = False, **kwargs):
    return DoorHandleEnv(right_base_layout=right_base_layout, compliant_osc=compliant_osc,
                         robot=robot, inner_force_limit=inner_force_limit, **kwargs)
