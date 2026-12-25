"""Run the right-hand door matrix with physics-rate diagnostics and optional preview."""
import argparse
from pathlib import Path

import mujoco
import numpy as np

from .environment import DoorHandleEnv, make_env
from .scripted_policy import ScriptedDoorPolicy
from .sensors import CAMERAS

YAWS = (-20, -10, 0, 10, 20)
SCENES = ("door01", "door07", "door09", "door10")


def handle_visible(env, handle):
    """Check the square frustum and raycast to the handle site through visual geometry."""
    model, data = env.sim.model._model, env.sim.data._data
    camera = data.camera(CAMERAS[1])
    ray = handle - camera.xpos
    local = ray @ camera.xmat.reshape(3, 3)
    half = -local[2] * np.tan(np.deg2rad(model.cam_fovy[camera.id] / 2))
    if np.max(np.abs(local[:2])) >= half:
        return False
    hit = np.array([-1], dtype=np.int32)
    groups = np.array([0, 1, 1, 1, 1, 1], dtype=np.uint8)
    mujoco.mj_ray(model, data, camera.xpos, ray / np.linalg.norm(ray), groups, True, -1, hit)
    return hit[0] >= 0 and model.geom(hit[0]).name.startswith("Door_handle")


class AuditEnv(DoorHandleEnv):
    def _pre_action(self, action, policy_step=False):
        super()._pre_action(action, policy_step)
        model, data = self.sim.model, self.sim.data
        q = data.qpos[:6]
        limits = model.jnt_range[:6]
        jac = self.robots[0].part_controllers["right"].J_full
        singular = np.linalg.svd(jac, compute_uv=False)
        self.minimum = np.minimum(self.minimum, [
            np.prod(singular), singular[-1], np.min(np.minimum(q - limits[:, 0], limits[:, 1] - q)),
        ])
        for a, b in data.contact.geom:
            if self.panel in (a, b) and (a in self.arm or b in self.arm):
                self.collisions += 1


def verify():
    successes = visible = collisions = trips = 0
    peaks = np.zeros(2)
    minima = np.full(3, np.inf)
    for scene in SCENES:
        env = AuditEnv(robot="JakaZu5", door_hand="right", right_base_layout="hinge_side",
                       wrist_gaze_init=True, compliant_osc=True, scene=scene, horizon=400)
        try:
            model = env.sim.model
            env.panel = model.geom_name2id("Door_panel")
            env.arm = {model.geom_name2id(name) for name in env.robots[0].robot_model.contact_geoms}
            for yaw in YAWS:
                env.placement_initializer.rotation = np.deg2rad(-90 + yaw)
                obs = env.reset()
                seen = handle_visible(env, obs["handle_pos"])
                visible += int(seen)
                env.minimum = np.full(3, np.inf)
                env.collisions = 0
                policy = ScriptedDoorPolicy(env, obs)
                for step in range(1, env.horizon + 1):
                    obs, _, done, info = env.step(policy.action(obs))
                    if info["success"] or done:
                        break
                limiter = env.force_limiter
                assert limiter.samples == 25 * step
                successes += int(info["success"])
                collisions += env.collisions
                trips += limiter.trips
                minima = np.minimum(minima, env.minimum)
                peaks = np.maximum(peaks, [limiter.peak_force, limiter.peak_torque])
                print(f"{scene} {yaw:+3d}° success={info['success']} steps={step} "
                      f"visible={seen} contacts={env.collisions} "
                      f"peak={limiter.peak_force:.2f} N {limiter.peak_torque:.2f} Nm "
                      f"yield={limiter.interventions} min={env.minimum.round(4)}", flush=True)
        finally:
            env.close()
    count = len(SCENES) * len(YAWS)
    print(f"success={successes}/{count} visible={visible}/{count} arm-panel={collisions} "
          f"trips={trips} peak={peaks} min(manipulability, sigma, margin rad)={minima}")
    assert successes >= 0.95 * count and visible == count
    assert collisions == 0 and trips == 0 and peaks[0] < 45 and peaks[1] < 12
    assert np.all(minima > 1e-5)


def preview():
    """Render the actual reset and bilateral grasp states at high resolution."""
    from PIL import Image, ImageDraw, ImageFont

    env = make_env(robot="JakaZu5", door_hand="right", right_base_layout="hinge_side",
                   wrist_gaze_init=True, compliant_osc=True, scene="door01")
    try:
        obs = env.reset()
        policy = ScriptedDoorPolicy(env, obs)
        model, data = env.sim.model._model, env.sim.data._data
        size, header, gutter = 896, 62, 8
        model.vis.global_.offwidth = model.vis.global_.offheight = size
        opt = mujoco.MjvOption()
        opt.geomgroup[0] = 0
        opt.sitegroup[:] = 0
        canvas = Image.new("RGB", (2 * size + gutter, 2 * (size + header) + gutter), "#18222c")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.truetype("DejaVuSans.ttf", 26)
        with mujoco.Renderer(model, height=size, width=size) as renderer:
            for row, stage in enumerate(("Reset", "Grasp")):
                if row:
                    for _ in range(160):
                        obs, _, _, info = env.step(policy.action(obs))
                        if policy.stage == "grasp" and policy.contact_steps >= 10:
                            break
                    state = info["task_state"]
                    assert state["left_finger_contacts"] and state["right_finger_contacts"]
                for col, camera in enumerate(CAMERAS):
                    renderer.update_scene(data, camera, scene_option=opt)
                    x, y = col * (size + gutter), row * (size + header + gutter)
                    draw.text((x + 20, y + 14), f"{stage}   /   {camera}", font=font, fill="white")
                    canvas.paste(Image.fromarray(renderer.render()), (x, y + header))
        path = Path("outputs/door_task/jaka_zu5_pgi140_preview.png")
        path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(path)
        print(path)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Also render the four-view PNG")
    if parser.parse_args().preview:
        preview()
    verify()
