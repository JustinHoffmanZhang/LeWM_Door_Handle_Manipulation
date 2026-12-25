"""Feedback demonstration policy for the simulated lever door (20 Hz)."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from door_scenes import SCENES
from .environment import HANDLE_PRESSED_RAD, make_env


def rotation(axis, radians):
    return Rotation.from_rotvec(axis * radians).as_matrix()


class ScriptedDoorPolicy:
    """Construct after env.reset(); call action(obs) once per control step.

    Reads the door's joint frames and contact state as a simulation expert.
    All movement, including the door's movement, results from robot actions.
    """

    def __init__(self, env, obs, *, smooth_align: bool = False):
        self.env = env
        self.jaka = env.robot_name == "JakaZu5"
        self.smooth_align = smooth_align or env.compliant_osc or self.jaka
        data, model = env.sim.data, env.sim.model
        hinge, lever = (model.joint_name2id(name) for name in env.door.joints[:2])
        self.hinge = data.xanchor[hinge].copy()
        self.hinge_axis = data.xaxis[hinge].copy()
        self.pivot = data.xanchor[lever].copy()
        self.turn_axis = data.xaxis[lever].copy()
        self.radius = obs["handle_pos"] - self.pivot
        # The tip sits in front of the spindle on both door variants.
        outward = np.sign(np.dot(self.radius, self.turn_axis)) * self.turn_axis
        self.lever_axis = -outward  # Inward axis used by pull probes.
        # Grip-site X spans the fingers, Z points from the palm to the tips.
        up = np.array([0.0, 0.0, 1.0])
        along = np.cross(outward, up)
        top_down = np.column_stack((outward, along, -up))
        self.grasp_rotation = rotation(along, np.deg2rad(-65)) @ top_down
        if self.jaka:
            self.grasp_rotation = rotation(along, 0.75 - np.pi / 2) @ top_down
            if env.door_hand == "right":
                self.grasp_rotation[:, :2] *= -1
        self.hinge_side = not self.jaka and env.door_hand == "right" and env.right_base_layout == "hinge_side"
        if self.hinge_side:
            # The mirrored wrist swaps the two fingers. Avoid a half-turn about grip Z.
            self.grasp_rotation[:, :2] *= -1
            # Negative door yaw brings the hand closest to the base.
            self.pull_tilt = np.array([0.75, 0.65, 0.0]) * np.clip(0.66 + outward[0], 0, 1)
        self.integral = np.zeros(3)
        self.stage = "approach"
        self.stage_steps = 0
        self.contact_steps = 0

    def _advance(self, stage):
        self.stage = stage
        self.stage_steps = 0
        self.integral.fill(0)

    def action(self, obs):
        state = self.env.get_task_state()
        both = state["left_finger_contacts"] and state["right_finger_contacts"]
        self.contact_steps = self.contact_steps + 1 if both else 0

        # Allow time for the wrist to align before inserting the fingers.
        if self.stage == "approach" and self.stage_steps >= 65:
            self._advance("align")
        elif self.stage == "align" and self.stage_steps >= 50:
            self._advance("grasp")
        elif self.stage == "grasp" and self.stage_steps >= 25 and self.contact_steps >= 4:
            self._advance("turn")
        elif self.stage == "turn" and state["handle_angle"] >= HANDLE_PRESSED_RAD and self.contact_steps >= 2:
            self._advance("pull")

        self.stage_steps += 1
        lever_angle = 0.0
        door_angle = state["door_angle"]
        if self.stage == "turn":
            # Depress the handle gradually, with limited lead over the measured angle.
            lever_angle = min(0.66, max(0.0, state["handle_angle"]) + 0.27, 0.027 * self.stage_steps)
        elif self.stage == "pull":
            lever_angle = 0.64
            # Ease into a fixed hold a few degrees beyond the threshold.
            # Do not keep advancing a relative target after opening the door.
            remaining = self.env.success_angle - door_angle
            lead = 0.04 if self.smooth_align else 0.06
            if remaining < lead:
                self.integral *= 0.6
                hold = 0.06 if self.jaka else 0.04
                lead *= np.tanh((remaining + hold) / lead)
            door_angle += lead

        # The joint axes define positive travel downward and outward.
        turn = rotation(self.turn_axis, lever_angle)
        swing = rotation(self.hinge_axis, door_angle)
        position = self.pivot + turn @ self.radius
        if self.stage == "approach":
            position -= 0.09 * self.grasp_rotation[:, 2]
        elif self.smooth_align and self.stage == "align":
            t = min(self.stage_steps / 20, 1.0)
            position -= 0.09 * (1 - t * t * (3 - 2 * t)) * self.grasp_rotation[:, 2]
        position = self.hinge + swing @ (position - self.hinge)
        orientation = swing @ turn @ self.grasp_rotation
        if self.jaka and self.stage == "pull":
            # Roll around the lever to unfold the wrist as the door approaches.
            tilt = -0.25 if self.env.door_hand == "right" else 0.25
            orientation = orientation @ Rotation.from_euler("y", tilt * door_angle).as_matrix()

        if self.hinge_side and self.stage == "pull":
            # As the door swings toward the pedestal, tilt the wrist about the
            # grip site to keep link 7 clear and avoid folding joint 4 to its stop.
            tilt = self.pull_tilt * min(door_angle, 1.0)
            orientation = orientation @ Rotation.from_rotvec(tilt).as_matrix()

        error = position - obs["robot0_eef_pos"]
        # Bounded integral compensates for steady tracking error under load.
        limit = 0.020 if self.smooth_align else 0.045
        if self.smooth_align and self.stage == "align":
            # Free-space tracking lag during insertion must not build a pullback.
            limit = 0.0
        self.integral = np.clip(self.integral + 0.08 * error, -limit, limit)
        delta_pos = (1.4 * error + self.integral) / 0.05
        wrist = Rotation.from_quat(obs["robot0_eef_quat_site"]).as_matrix()
        delta_rot = Rotation.from_matrix(orientation @ wrist.T).as_rotvec() * (2 / 0.5)
        gripper = -1 if self.stage in ("approach", "align") else 1
        return np.clip(np.r_[delta_pos, delta_rot, gripper], -1.0, 1.0)


def run_episode(seed, randomize, horizon, gif=None, scene=None, *,
                door_hand="left", wrist_gaze_init=False, robot="Panda", compliant_osc=False):
    env = make_env(robot=robot, compliant_osc=compliant_osc, scene=scene, seed=seed, randomize_placement=randomize, horizon=horizon,
                   camera_obs=gif is not None, door_hand=door_hand, wrist_gaze_init=wrist_gaze_init)
    if gif is not None:
        from PIL import Image
        from robosuite import macros
    frames = []
    try:
        obs = env.reset()
        initial_handle = obs["handle_pos"].tolist()
        policy = ScriptedDoorPolicy(env, obs)
        stages = {}
        release = {}
        for step in range(1, horizon + 1):
            action = policy.action(obs)
            if policy.stage == "pull" and policy.stage not in stages:
                state = env.get_task_state()
                release = dict(press_deg=float(np.rad2deg(state["handle_angle"])),
                               tip_drop_m=initial_handle[2] - float(obs["handle_pos"][2]),
                               bolt_retraction_m=state["bolt_retraction_m"],
                               door_deg=float(np.rad2deg(state["door_angle"])))
            stages.setdefault(policy.stage, step)
            obs, _, done, info = env.step(action)
            if gif is not None and (step % 4 == 1 or info["success"] or done):
                rgb = obs["agentview_image"]
                frames.append(Image.fromarray(rgb[::-1] if macros.IMAGE_CONVENTION == "opengl" else rgb))
            if info["success"] or done:
                break
        if frames:
            gif.parent.mkdir(parents=True, exist_ok=True)
            frames[0].save(gif, format="GIF", save_all=True, append_images=frames[1:],
                           duration=200, loop=0)
        state = info["task_state"]
        return dict(scene=scene, seed=seed, randomize=randomize, success=bool(info["success"]),
                    steps=step, mechanism="downward_lever_slide_v1", pull_start=release,
                    stage_start_steps=stages, initial_handle_xyz_m=initial_handle,
                    door_deg=float(np.rad2deg(state["door_angle"])),
                    handle_deg=float(np.rad2deg(state["handle_angle"])))
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, help="Door configuration ID")
    parser.add_argument("--robot", choices=("Panda", "JakaZu5"), default="Panda")
    parser.add_argument("--compliant-osc", action="store_true")
    parser.add_argument("--door-hand", choices=("left", "right"), default="left")
    parser.add_argument("--wrist-gaze-init", action="store_true")
    parser.add_argument("--seed", type=int, default=0, help="First episode seed")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--randomize", action="store_true", help="Randomize door placement")
    parser.add_argument("--steps", type=int, default=400, help="Maximum steps per episode")
    parser.add_argument("--gif", type=Path, help="Save the first episode from agentview")
    parser.add_argument("--report", type=Path, help="Write per-episode results as JSON")
    args = parser.parse_args()
    if args.episodes < 1 or args.steps < 1 or args.seed < 0:
        parser.error("episodes and steps must be positive; seed must be nonnegative")
    results = []
    for index in range(args.episodes):
        result = run_episode(args.seed + index, args.randomize, args.steps,
                             args.gif if index == 0 else None, args.scene,
                             robot=args.robot, compliant_osc=args.compliant_osc,
                             door_hand=args.door_hand, wrist_gaze_init=args.wrist_gaze_init)
        results.append(result)
        print(json.dumps(result), flush=True)
    successes = sum(result["success"] for result in results)
    print(f"Success: {successes}/{len(results)}")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return int(successes != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
