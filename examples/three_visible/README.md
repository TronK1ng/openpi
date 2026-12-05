# Ordered placement with three visible objects

This example defines a custom LIBERO tabletop task for comparing an OpenPI π₀.₅ supervised baseline, offline RECAP-style post-training, and online RL Token (RLT) post-training. The three policies use the same language instructions, camera observations, action interface, and evaluation protocol.

## Current evidence

The scripted expert completed **8 of 8** headless CPU development trials in **487–527 control steps**. This check exercises the placement order and full success predicate within the 650-step budget. The fixed 24-case held-out panel passed expert replay in all 24 cases. Native `agentview` segmentation verified that all three targets were visible at reset in all 24 held-out scenes and all 200 accepted demonstration scenes. Every target occupied at least 167 pixels on the held-out panel and at least 112 pixels on the training panel. Both audits used MuJoCo 3.3.1 and Robosuite 1.4.0. A saved intermediate π₀.₅ SFT checkpoint loaded successfully on an RTX 4090 and completed a 40-step development rollout with two policy calls.

A separate RLT integration run trained the RL token on two real expert observations, updated the actor on live simulator experience, reloaded the learner, and completed a short paired rollout.

A RECAP development run fit and reloaded a value head on 1,125 real frames from two demonstrations and two autonomous failure rollouts. Its advantage labels and policy preflight passed. An abstract OpenPI initialization and the frozen checkpoint matched all 71 parameter paths, shapes, and dtypes, including 20 LoRA leaves. Four RECAP LoRA optimizer steps completed using these labels. The saved optimizer counters confirmed all four updates. After reloading the new checkpoint, the positive-conditioned policy returned finite `20 × 7` native actions and ran a separate 40-step development rollout.

## Formal held-out evaluation

The π₀.₅ SFT policy completed all 24 held-out trials with zero complete three-object sequences. Two trials settled the first object, seven ended with an order violation, and seventeen reached the 650-step limit. The evaluation matched all 24 video hashes and telemetry archives. [Audited SFT summary](evidence/formal_sft_summary.json)

The formal RECAP policy completed all 24 held-out trials with 0 complete sequences. 1 trial settled the first object, 5 ended with an order violation, and 19 reached the 650-step limit. All 24 video hashes and telemetry archives matched. [Audited RECAP summary](evidence/formal_recap_summary.json)

The formal RLT run is in progress. The RECAP value checkpoint reloaded successfully after 1,830 updates. Its 58,281 mixed frames have 23,312 positive labels and 34,969 negative labels. RLT fitted its token on 1,800 real demonstration prefixes, and an online actor optimizer step sampled actor-generated replay. [Verified post-training inputs](evidence/formal_posttraining_inputs.json)

The recorded run uses 60 autonomous RECAP episodes and 60 demonstrations, followed by 1,000 LoRA updates with batch size 8 and condition dropout 0.3. RLT uses a 60-frame prefix stride, three token epochs, and 160 online training episodes. It runs the PyTorch backend with two frozen-policy warm-up episodes, 100 warm-up updates, batch size 16, and five updates per executed online action chunk. The evidence file gives the effective settings and the separate reset seed ranges.

## Task and evaluation

Each panel entry specifies an ordered triple of distinct objects from alphabet soup, butter, chocolate pudding, cream cheese, and tomato sauce. All three targets are present from reset at separate tabletop positions. The seed controls placement, pose, and the assignment of objects to slots, so the instructed order does not map to fixed positions. The policy receives an instruction to place the first, second, and third named objects in the same box.

The Franka Panda simulation runs at **20 Hz**, with at most **650 low-level steps** per trial. There are no initial waiting steps. The policy replans every **20 steps** and returns a chunk of seven-dimensional native `OSC_POSE` actions. Inputs are front and wrist RGB, the eight-dimensional robot observation, and the instruction.

The scene checks physical events in order for each object. A valid grasp requires simultaneous contact with both fingers. A valid lift requires maintained two-finger contact and at least 3 cm of lift for three steps. The object then has to be released over the box and stably rest inside it for six steps before the next object can be handled. Premature grasp or stable placement of a later object ends the trial as an order violation. An object leaving the box after placement ends the trial as an escape. Full success requires all three grasp, lift, release, and settle sequences to occur in order, with every object retained and stable at least 42 steps after the last release. The remaining episodes end at the step limit. The evaluator records intermediate events and retains failed trials in the denominator.

Training, development, and final evaluation use disjoint seed ranges. Use one fixed held-out panel across the learned policies. Keep its scenes out of the demonstrations, experience collection, and hyperparameter selection. Report full task success and per-stage counts, actual interaction steps and policy queries, training seed, and compute use. RECAP collects experience in batches and optimizes offline between batches. RLT updates from its online replay. Record executed simulator steps for RECAP experience collection and for RLT warmup and actor rollouts separately. The comparison script reports the observed budgets and the number of identical initial observation hashes in each pair. Report the final scores at the budgets actually used in the experiment.

## Policy variants

| Variant | Training and evaluation |
| --- | --- |
| OpenPI SFT | Initialize from the public π₀.₅ DROID checkpoint. Fit normalization on the selected demonstrations and LoRA-fine-tune the native tabletop policy. Verify that the saved checkpoint loads and returns finite `20 × 7` actions. |
| RECAP-style offline post-training | Start from the same SFT checkpoint. Pack demonstrations and autonomous rollouts, retaining both outcomes. Build finite-horizon returns, fit a 201-bin value head on frozen, pooled OpenPI prefix features, and derive frame-aligned N-step advantage labels. Fine-tune with advantage-conditioned prompts and dropout. Evaluate with positive conditioning. This implementation uses the tabletop value head and OpenPI π₀.₅, with no human corrections in the data pipeline. |
| RLT | Freeze the same SFT OpenPI backbone. Train the causal token encoder and decoder on demonstration prefix features. Use the encoded token, proprioception, and OpenPI reference chunk in a lightweight TD3-style actor–critic. Collect fresh transitions online and retain the executed actions, including truncated final chunks. Use sparse full-task success reward for the main comparison. Any placement-shaped reward run is a separate ablation. |

See the [RECAP paper](https://arxiv.org/abs/2511.14759) and [RL Token paper](https://arxiv.org/abs/2604.23073) for the reference methods, and the [RLinf release](https://github.com/RLinf/RLinf/releases/tag/v0.4) for the reusable token implementation.

## Reproduction entry points

The commands below assume the source bundle is installed at `examples/three_visible/` in an OpenPI checkout. Use a LIBERO environment with MuJoCo and Robosuite for simulation, a compatible OpenPI JAX environment for policy inference and training, and PyTorch with the pinned RLinf token modules for RLT. EGL is used for headless rendering. Data and video tools additionally require NumPy, SciPy, PyArrow, PyAV, ImageIO, `imageio-ffmpeg`, and FFmpeg with `libx264`. The optional PNG export requires Pillow. Install the [public LIBERO task assets](https://github.com/Lifelong-Robot-Learning/LIBERO) and obtain the [public OpenPI π₀.₅ DROID checkpoint](https://github.com/Physical-Intelligence/openpi#fine-tuned-models) through their upstream instructions. Review the terms that accompany each upstream asset.

```bash
EXAMPLE=examples/three_visible
RUNS=runs/three_visible
SIM_PY=/path/to/libero-python
OPENPI_PY=/path/to/openpi-python
export PYTHONPATH="$EXAMPLE${PYTHONPATH:+:$PYTHONPATH}"

# Recreate the eight-case CPU expert check.
"$SIM_PY" -B "$EXAMPLE/three_visible_data.py" preflight \
  --run "$RUNS/expert_dev" --split development --episodes 8

# Verify target visibility on each panel before using it for a reported run.
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$SIM_PY" -B \
  "$EXAMPLE/verify_three_visible_camera.py" \
  --panel "$RUNS/expert_dev/configs/panel.json" \
  --output "$RUNS/expert_dev/results/agentview_visibility.json" --save-rgb
```

Repeat the visibility check on the actual training and held-out panels. The verifier counts native `agentview` geometry-ID pixels for each target and records the seed, ordered objects, geometry IDs, and panel hash. The default acceptance threshold is 32 pixels per object. A failing panel produces a JSON result and a nonzero exit status.

Use the `evaluation` split of the same `preflight` command with 24 cases to create `$RUNS/evaluation/configs/panel.json` and verify the scripted expert on those cases. For training, verify the accepted demonstration seeds and the separate policy-experience panel.

### Supervised baseline

Run `three_visible_data.py collect --run <expert-run> --episodes <count> --candidates <attempt-budget>` inside a new run directory to create the LeRobot v2.1 demonstration dataset and its raw episode records. Create a new run-local JSON configuration for `train_openpi.py`. It expects `dataset`, `base_params`, and `openpi_root` as resolved local paths, plus `episodes`, `steps`, and `batch_size`. The initialization directory ends in `pi05_droid/params`. Expose a single CUDA device to the training process and use the same normalization assets at inference.

```bash
TRAIN_CONFIG="$RUNS/sft/configs/openpi_training.json"
JAX_PLATFORMS=cpu "$OPENPI_PY" -B "$EXAMPLE/train_openpi.py" "$TRAIN_CONFIG" preflight
JAX_PLATFORMS=cpu "$OPENPI_PY" -B "$EXAMPLE/train_openpi.py" "$TRAIN_CONFIG" stats
JAX_PLATFORMS=cuda "$OPENPI_PY" -B "$EXAMPLE/train_openpi.py" "$TRAIN_CONFIG" train
JAX_PLATFORMS=cuda "$OPENPI_PY" -B "$EXAMPLE/train_openpi.py" "$TRAIN_CONFIG" verify
```

Serve the baseline with `policy_http.py --policy openpi_policy:make_policy --policy-config <policy-config> --port 8000`. The policy JSON has a `training_config` key pointing to the run-local training config. The rollout command runs from the LIBERO environment against the fixed panel.

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$SIM_PY" -B "$EXAMPLE/three_visible_rollout.py" \
  --policy-url http://localhost:8000 --panel "$RUNS/evaluation/configs/panel.json" \
  --output-dir "$RUNS/sft_eval" --checkpoint-id sft
```

Each new output directory contains `results/rollout/summary.json`, `episodes.jsonl`, per-episode state and executed-action traces, and RGB videos. Use `--save-training-data` on a separate training-only panel to also write both camera streams and raw episodes for offline post-training. Evaluation-only runs omit these raw training episodes.

### RECAP and RLT

For RECAP, collect training experience with the shared SFT policy. Run `pack_recap_experience.py` with `--demo-raw`, `--rollout-raw`, and `--output` to produce a mixed LeRobot dataset and `frames.npz`. Run `recap_targets.py returns` on the frame index, extract one pooled feature per frame with `extract_three_visible_features.py --mode pooled`, fit `recap_value.py train`, and use its frame-keyed values with `recap_targets.py label`. Run `train_recap_policy.py <config> preflight`, `train`, and `verify` in the OpenPI environment. Serve `train_recap_policy:make_policy` with the matching policy configuration and evaluate it with the shared rollout command.

For RLT, set `RLINF_PATH` to a checkout of RLinf v0.4 at `2348ece3df113874671478be1360ae3115b346e3`. The trainer loads its standalone tokenizer directly and supports a PyTorch TD3 learner without the distributed RLinf scheduler. Collect demonstration prefix features with `extract_three_visible_features.py --mode tokens` and pass the stored feature shards to `train_rlt_token.py train --input <shard> --output <token-checkpoint>`. Repeat `--input` for each shard. Launch `openpi_feature_service.py` with the common SFT policy config. `run_rlt_online.py train` takes the feature-service URL, token checkpoint, fresh training panel, and a separate evaluation panel. The `eval` command loads a learner checkpoint and runs the same tabletop metrics. Report the exact feature/token checkpoint, warm-up budget, reward mode, and number of executed control steps alongside the results.

## Source and asset boundaries

The task-specific Python and BDDL sources are required to recreate the scene even with an installed LIBERO package. Bundle the following support files together with the experiment entry points. Keep `three_object_box.bddl` next to `libero_scene.py`.

| Needed by | Support files |
| --- | --- |
| Scene, expert, and camera verification | `collect.py`, `libero_scene.py`, `three_object_box.bddl` |
| Expert packing and RECAP experience packing | `pack.py` |
| Rollout and HTTP transport | `eval_libero_object.py`, `policy_http.py`, `evaluate_tabletop.py`, `tabletop_scene.py` |
| OpenPI training and policy loading | `train_openpi.py`, `openpi_policy.py` |

Use upstream assets and checkpoints under their respective licenses. Generate the demonstrations, policy trajectories, media, and weights locally. Record exact dependency revisions, configuration and panel hashes, and checkpoint load results with each experiment.
