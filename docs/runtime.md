# BC runtime for Isaac Sim

The runtime loads a Stage 02 `bc_mlp_v1` checkpoint with its saved actor widths, policy
weights, state normalization, and action contract. It restores `best.pt`, `last.pt`,
and numbered checkpoints. It needs the local DINOv2-Small model and the live measurements.
The trainer's dataset, cache files, and optimizer are unnecessary during live inference.
The runtime validates the saved schema, action contract, and feature producer against
the local model. The selected device applies to the frozen backbone and policy.

## Reference versions and compatible interfaces

- BFM `fb-aw-decoupled` at `7e79f845fb58c65f0751a720ba4e15ba4f7ad595`. The six files in
  `reference/bfm_runtime/` match this branch byte for byte. The runtime uses its raw image
  decoding, ROS QoS, monotonic receipt ages and camera skew, single-worker simulation
  deadlines, warmup, result expiry, and canonical action stream. The GitHub BFM default
  branch at `7e180b249f6a8308d9eb2e9a989cc56a0aa9ee09` has the synchronous implementation
  and lacks `bfm/fb/async_runtime.py`. The decoupled branch is the asynchronous reference.
- Synthetic / Isaac `main` at `909625dd1495e31d7342c7b3405fb1c44fe62559`. Its
  `bfm_contract.py` declares `PHYSICS_HZ = 60.0`. The launcher applies and reports this
  value. The ROS bridge uses the existing `dynamic_biped/msg/BfmAction` interface. The
  BfmAction provenance fields describe recorded operator input and use their zero/empty
  defaults for policies.

| Direction | Topic | ROS type |
| --- | --- | --- |
| Subscribe | `/clock` | `rosgraph_msgs/msg/Clock` |
| Subscribe | `/robot/state/joint_states` | `sensor_msgs/msg/JointState` |
| Subscribe | `/sensors/camera/head/image_raw` | `sensor_msgs/msg/Image` |
| Subscribe | `/sensors/camera/left_wrist/image_raw` | `sensor_msgs/msg/Image` |
| Subscribe | `/sensors/camera/right_wrist/image_raw` | `sensor_msgs/msg/Image` |
| Publish in closed-loop | `/bfm/action` | `dynamic_biped/msg/BfmAction` |

Subscriptions use depth-1 best effort and the action publisher uses depth-1 reliable.
The executor keeps the latest samples and takes immutable snapshots. It reads the
58 measured joints by name in the training contract's order, first positions and then
velocities. Camera freshness is the age since monotonic local receipt. Camera skew
is the difference between camera receipt times. These are the BFM live conventions,
separate from the Zarr converter's recorder and frame timestamp checks.

The worker builds the training representation with the original `preprocess_rgb`
function and the frozen DINOv2 model. Each camera uses 518-pixel, bicubic-antialiased
RGB letterboxing and ImageNet normalization. The three preprocessed cameras run as
one float32 backbone batch. The worker uses the CLS token in head, left wrist,
right wrist order. PyTorch's base version must match the cache producer, and the
Transformers version, eager attention, local model weights/configuration,
preprocessing identity, and TF32 settings are checked against the checkpoint. A CPU
or CUDA build suffix can differ. Actual GPU/CPU numerical equivalence depends on the
producer and runtime devices, batch grouping, and kernels. The BC policy takes raw
proprioception and applies its saved state normalizer internally. The MLP uses the
Stage 02 float32 matmul setting. Cached representations can be checked using
`BCRuntime.predict_cached`.

The action is an absolute target in left arm, left hand, right arm, right hand
order. Denormalization uses `ActionNormalizer`. An exact normalized upper rail
maps to the declared upper bound to remove a possible floating-point overshoot of
one ULP at the bridge's strict limit. The existing Synthetic bridge forwards arm
radians and rounds the logical hand values to controller commands. BC stamps
each publication with the selected simulation clock sample and a session ID and
monotonic action ID. It publishes only the canonical action to the existing bridge.

## Scheduling and diagnostics

`configs/runtime/isaac_ros2.yaml` sets 60 Hz declared physics, 15 Hz policy, a 2-second
receive age limit, optional camera receive skew disabled, a 2-second clock-progress
watchdog, 10 successful warmup inferences, and at most 300 policy deadlines.
The physics field describes the external launcher setting. Stage 02 checkpoints
record the action contract but omit the measured physics rate, so confirm the
actual Isaac rate and the training dataset metadata on the laboratory server.
CLI options override YAML. Pass `--mode closed-loop` explicitly to create an action
publisher. Shadow mode creates no publisher and runs the complete prediction path.

A single worker takes at most one request at a time. Deadlines during a busy worker
are skipped. Clock jumps coalesce missed policy periods. The ROS executor rechecks
the request's age, current streams, clock progress, and competing publishers before
publication. Late results are dropped after the next nominal deadline, and
publications remain separated by at least one policy period. Reset, stopped clock,
invalid observations, and worker or publication failure terminate the run. Shutdown
joins the single worker and discards any remaining result. The runtime stops sending
commands on failure and leaves the existing controller behavior in effect. In Isaac,
pause or stop the timeline when ending a rollout.

Each run creates an exclusive directory under `runs/runtime/` with
`metadata.json`, periodic `diagnostics.jsonl`, and a final `summary.json`.
Set `--report-interval-s` to change report cadence. Counts distinguish submitted and
completed requests, missing sources, rejected observations, busy deadlines, coalesced
periods, stale results, worker failures, warmup, shadow completions, and publications.
Rates use elapsed wall or simulation seconds since startup and are cumulative. Startup
and warmup lower those averages. Publication counts describe DDS publish calls.

| Metric | Measurement |
| --- | --- |
| `inference` within `timings_ms` | Wall time within one prediction, including the action's transfer to the host and denormalization |
| `preprocessing`, `dinov2`, `bc_policy` | With `--profile-inference`, CPU wall time or CUDA stream event interval for each stage |
| `snapshot_to_decision_ms` | Time from accepted buffer snapshot to the executor's final decision |
| `oldest_observation_to_decision_ms` | Time from the oldest source's local receipt to the final decision |
| `result_delay_sim_s` | Simulation time from the request's clock to the decision's clock |

CUDA event results are collected after the action transfer completes the stream. Throughput depends on
inference cost, render load, and the real-time factor of Isaac. The configured
15 Hz is a scheduling target. Measure actual result and publication rates in the
laboratory.

## Apply and verify offline

In the repository at the committed Stage 02 baseline, save either artifact as
`bc.patch` and run:

```bash
cd /workspace/BC_for_humonoid
git apply --check bc.patch
git apply bc.patch
source venv-bc/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q -rs

dataset=/workspace/BFM_for_humonoid/data/zarr_decoupled_v4/batch5
checkpoint=runs/batch5-medium/checkpoints/best.pt
python tools/verify_runtime_equivalence.py --checkpoint "$checkpoint" --dataset "$dataset" \
  --device cuda:0 --samples 16
```

Set `checkpoint` and `dataset` to the actual saved checkpoint and its source dataset.
The comparison validates the manifest fingerprint and all cache episode checksums,
uses matching current transitions, and checks contiguous RGB endpoints against the
prior `next_obs` used by the producer. It reports maximum and mean absolute
feature and normalized-action differences, plus physical differences separately for
each arm in radians and each hand on the 0–100 scale. It checks bitwise equality
between direct policy invocation and the runtime on the same cached tensors.
The command defaults to zero absolute tolerance, matching the bitwise equality
observed on synthetic CPU data produced by pinned BFM with the same PyTorch
release. CUDA or mixed hardware/batching can introduce different rounding.
The report still prints all differences if a limit is exceeded. Use
`--feature-atol` and `--action-atol` only with a measured and justified error
budget for the producer/runtime pair.

## Laboratory ROS2 and Isaac procedure

Use the ROS2 Jazzy Python ABI for `venv-bc` (typically Python 3.12). Keep the same
`ROS_DOMAIN_ID` and discovery settings as the production launchers. The sourced
`exo2isaacsim` workspace must include the matching custom messages. If it needs a
build, follow Synthetic's workspace build procedure before starting the simulation.

**Terminal 1** opens the requested scenario. Confirm the launcher reports effective
60 Hz physics. The timeline stays paused until manually started.

```bash
cd /workspace/Synthetic_data_collection_with_ExoSuit
bash launch_bfm_isaac.sh v1_2_manipulation_orange_left
```

**Terminal 2** starts the policy bridge and existing hand controller. Stop collection,
ExoSuit teleoperation and any other policy producer before using it.

```bash
cd /workspace/Synthetic_data_collection_with_ExoSuit
bash start_bfm_policy_control.sh
```

**Terminal 3** initializes BC's ROS environment, verifies the graph and can run the
separate DDS smoke tests. Those tests publish only to unique test topics.

```bash
cd /workspace/BC_for_humonoid
source /opt/ros/jazzy/setup.bash
source /workspace/Synthetic_data_collection_with_ExoSuit/exo2isaacsim/install/setup.bash
source venv-bc/bin/activate
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
python -m pytest -q -rs tests/test_stage03_ros.py
ros2 interface show dynamic_biped/msg/BfmAction
for topic in /clock /robot/state/joint_states /sensors/camera/{head,left_wrist,right_wrist}/image_raw /bfm/action; do
  ros2 topic info "$topic" --verbose
done
```

Press **PLAY** in Isaac before launching BC. Run shadow first, check the log
directory printed at startup, and confirm the run completed inference without
publishing or causing policy-driven motion.

```bash
checkpoint=runs/batch5-medium/checkpoints/best.pt
python tools/run_policy_ros.py --config configs/runtime/isaac_ros2.yaml \
  --checkpoint "$checkpoint" --device cuda:0 --mode shadow --profile-inference
```

Look at the printed `summary.json` under `runs/runtime/`. Expect positive inference
completions and zero publications in shadow. If results expire, compare
`dinov2`, `inference`, `snapshot_to_decision_ms`, and simulation time progression.
A clock watchdog shutdown means `/clock` was missing, paused, or stopped advancing
for the configured interval. For observation faults, check the named source ages,
camera receipt skew, and the joint state messages' names and velocities.

Then keep or restart Isaac at a known initial state, press **PLAY**, and use the
same checkpoint for the explicit closed-loop smoke rollout. After warmup inspect
the policy and bridge topics from another ROS-sourced terminal. Stop the BC process
or let its bounded rollout finish, then pause Isaac.

```bash
python tools/run_policy_ros.py --config configs/runtime/isaac_ros2.yaml \
  --checkpoint "$checkpoint" --device cuda:0 --mode closed-loop \
  --max-policy-steps 90 --profile-inference

# In a separate ROS-sourced terminal, while the closed-loop rollout is running:
ros2 topic info /bfm/action --verbose
ros2 topic echo /bfm/action --once
ros2 topic hz /bfm/action
ros2 topic hz /clock
ros2 topic echo /robot_arm_joint_command --once
ros2 topic echo /bfm/command/hand_target --once
```

Confirm valid stamped actions, one policy publisher, and the bridge's downstream
commands. Target attainment and manipulation success are separate laboratory checks.
The cloud checks use synthetic input and CPU. CUDA, live ROS2, Isaac execution, and
real-recording equivalence require the laboratory environment.
