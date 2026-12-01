"""Validate physics and task interfaces; fixture torques are NOT robot demonstrations."""

import json
from pathlib import Path

import mujoco
import numpy as np

from .environment import TASK_STATE_FIELDS, make_env
from .scripted_policy import ScriptedDoorPolicy


def check_fixture():
    """Isolate the exact project MJCF to test the mechanism without robot interference."""
    model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "assets" / "lever_door.xml"))
    assert model.nv == 3 and model.nu == 0, "Hinge, spindle and bolt must be passive"
    hinge, handle, bolt = (model.joint(name).id for name in ("hinge", "latch_joint", "bolt_slide"))
    hq, lq, bq = model.jnt_qposadr[[hinge, handle, bolt]]
    hd, ld = model.jnt_dofadr[[hinge, handle]]
    results = {}
    for name, target in (("neutral", 0), ("lift", -0.25), ("shallow_press", 0.25), ("press", 0.62)):
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        tip = model.site("handle").id
        start_height = data.site_xpos[tip, 2]
        peak = 0.0
        for step in range(3700):
            # Let the spindle settle before the same diagnostic pull in every trial.
            data.qfrc_applied[hd] = 0.5 if step >= 700 else 0.0
            data.qfrc_applied[ld] = 16 * (target - data.qpos[lq]) - 0.6 * data.qvel[ld]
            mujoco.mj_step(model, data)
            peak = max(peak, float(data.qpos[hq]))
        results[name] = dict(max_door_angle_rad=peak, handle_angle_rad=float(data.qpos[lq]),
                             bolt_retraction_m=float(data.qpos[bq]),
                             tip_drop_m=float(start_height - data.site_xpos[tip, 2]))
    for name in ("neutral", "lift", "shallow_press"):
        assert results[name]["max_door_angle_rad"] < 0.03, name
    assert results["press"]["max_door_angle_rad"] > np.pi / 3
    assert results["press"]["bolt_retraction_m"] > 0.011
    assert results["press"]["tip_drop_m"] > 0.04

    # Release, close against the bevel, then pull on the re-latched door.
    data.qfrc_applied[:] = 0
    for _ in range(1500):
        mujoco.mj_step(model, data)
    assert abs(data.qpos[lq]) < 0.06 and data.qpos[bq] < 0.002
    results["spring_return_angle_rad"] = float(data.qpos[lq])
    peak_retraction = 0.0
    for _ in range(2200):
        data.qfrc_applied[hd] = -3.0 - data.qvel[hd]  # Damped closing effort.
        mujoco.mj_step(model, data)
        peak_retraction = max(peak_retraction, float(data.qpos[bq]))
    assert peak_retraction > 0.01 and abs(data.qpos[hq]) < 0.01
    data.qfrc_applied[hd] = 0.5
    for _ in range(1200):
        mujoco.mj_step(model, data)
    assert abs(data.qpos[hq]) < 0.03 and data.qpos[bq] < 0.002
    results["relatched_door_angle_rad"] = float(data.qpos[hq])
    results["diagnostic_only"] = True
    return results


def check_environment():
    env = make_env(horizon=400)
    try:
        obs = env.reset()
        initial_qpos = env.sim.data.qpos.copy()
        initial_handle = obs["handle_pos"].copy()
        assert env.action_dim == 7
        assert obs["task_state"].shape == (len(TASK_STATE_FIELDS),)
        assert not env.get_task_state()["success"]
        action = np.zeros(env.action_dim)
        action[-1] = -1
        for index in range(env.horizon):
            obs, _, done, info = env.step(action)
            assert done == (index == env.horizon - 1)
            np.testing.assert_allclose(obs["task_state"], [info["task_state"][key] for key in TASK_STATE_FIELDS])
            assert not info["success"]
        idle_state = env.get_task_state()
        assert abs(idle_state["door_angle"]) < 0.02
        obs = env.reset()
        np.testing.assert_allclose(env.sim.data.qpos, initial_qpos, atol=1e-12)
        np.testing.assert_allclose(obs["handle_pos"], initial_handle, atol=1e-12)
        assert env.sim.data.time == 0 and not env.done
        assert env._physics_events == []
        for invalid in (np.full(7, np.nan), np.zeros(6), np.full(7, 2.0)):
            try:
                env.step(invalid)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid action was accepted")
        assert env.sim.data.time == 0

        start_eef = obs["robot0_eef_pos"].copy()
        action[0] = 0.2
        for _ in range(5):
            obs, _, _, _ = env.step(action)
        action[0] = 0
        for _ in range(10):
            obs, _, _, _ = env.step(action)
        eef_delta = obs["robot0_eef_pos"] - start_eef
        assert eef_delta[0] > 0.005, "World-X OSC action did not move the end effector"
        # Panda's two finger joints share an axis and have opposite signed ranges.
        open_width = float(obs["robot0_gripper_qpos"][0] - obs["robot0_gripper_qpos"][1])
        action[-1] = 1
        for _ in range(20):
            obs, _, _, _ = env.step(action)
        closed_width = float(obs["robot0_gripper_qpos"][0] - obs["robot0_gripper_qpos"][1])
        assert closed_width < open_width - 0.01, "Gripper did not close"
        action[-1] = -1

        # Count qualifying samples during a robot rollout (teleporting the door
        # alone can put it inside the arm). Use the same pre/post-step API as a collector.
        obs = env.reset()
        policy = ScriptedDoorPolicy(env, obs)
        consecutive = 0
        for _ in range(env.horizon):
            obs, _, done, info = env.step(policy.action(obs))
            above = info["task_state"]["door_angle"] >= env.success_angle
            consecutive = consecutive + 1 if above else 0
            assert info["success"] == (consecutive >= env.success_hold_steps)
            if info["success"] or done:
                break
        assert info["success"]
        assert "success" in info["events"]
        obs = env.reset()
        assert not env.get_task_state()["success"] and obs["task_state"][TASK_STATE_FIELDS.index("success")] == 0

        # Exercise actual latch contact through the environment's physics-step hooks.
        # External torque here is diagnostic, never part of the action interface.
        contact_events = []
        env.sim.data.qfrc_applied[env.hinge_dof] = 0.5
        for _ in range(40):
            start = float(env.sim.data.time)
            _, _, _, info = env.step(action)
            for event in info["physics_events"]:
                assert start - 1e-9 <= event["time"] <= env.sim.data.time + 1e-9
            contact_events.extend(info["physics_events"])
        assert any(event["contact"] == "latch_frame_contacts" and event["event"] == "started"
                   for event in contact_events)
        assert env.get_task_state()["latch_frame_contacts"] > 0
        assert env.get_task_state()["latch_normal_force"] > 0
        env.reset()
        assert env._physics_events == [] and np.all(env.sim.data.qfrc_applied == 0)
        return {"idle_steps": env.horizon, "idle_final_state": idle_state,
                "reset_reproducible": True, "invalid_actions_rejected": True,
                "success_hold_and_reset": True, "physics_contact_events": contact_events,
                "world_x_action_eef_delta_m": eef_delta.tolist(),
                "gripper_open_width_m": open_width, "gripper_closed_width_m": closed_width}
    finally:
        env.close()


def main():
    report = {"fixture": check_fixture(), "environment": check_environment(), "passed": True}
    output = Path(__file__).resolve().parents[1] / "outputs" / "door_task" / "validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"PASS: {output}")


if __name__ == "__main__":
    main()
