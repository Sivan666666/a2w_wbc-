# Confirmed task: full UniFP migration to A2W+Z1

B2 task baseline: 37315e0e09d71976eb4472aab86cb7a69e2f9916. Fresh training: seed1, 4096 environments, 20000 updates, 24 steps/update (1,966,080,000 samples). Preserve original PPO/estimator, command sampling, randomization, compliance target and force curriculum (>8000*24 control steps). No B2 weight transfer.

Actions: 12 leg positions + 4 wheel velocities + 6 arm positions; independent gripper position PD with observable state/target. Adapt incompatible gait rewards for rolling; use external e7b0ed8 WheelV2 grouping and necessary actuator parameters. Supplement full EE orientation. Keep full floating dynamics. No WC4 modification, real robot or contact manipulation.

Evaluation: final model noforce/force x seeds1/2/3, each64 environments x60s (5s warmup, original metric protocol); one fixed command sequence32 environments x90s and one continuous90s video. No extra comparison training. Historical frozen results read-only.

Stop after scope, or early on persistent short-episode reset loop, lost effective task coverage, numerical/runtime failure. Save failures and actual completed budget. No minimum improvement threshold.

Deliver source, effective configuration, commands, hashes, original logs, force evidence, video, failures, index/checksums and coverage. Full models/data stay server-side; local lightweight reports and requested video. Freeze immutable evidence and return for independent review.

Confirmed follow-up: retain zero base-force channels; use original sampled orientation target with exp(-angle^2/.25), weight1 alongside position weight2 and observable target; filter only fixed components, retain movable self-collisions and original roll .8/pitch1.0/timeout termination. No blanket self-collision disable.
