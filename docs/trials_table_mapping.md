# Mapping of Raw Acquisition Streams to the NWB Trials Table

This document describes how the NWB `acquisition` container and the `trials` table
are constructed from the raw dynamic foraging acquisition streams.

Reference asset used while mapping:
[behavior_836626_2026-05-20_14-19-10_processed_2026-05-21_17-40-47](https://codeocean.allenneuraldynamics.org/data-assets/49d1b596-c1a0-4c52-a3dd-26181f4b2b55/behavior_836626_2026-05-20_14-19-10_processed_2026-05-21_17-40-47).

Trial column descriptions are derived from
[`nwb_trial_column_info.json`](https://github.com/AllenNeuralDynamics/aind-fip-nwb-base-capsule/blob/main/code/util/nwb_trial_column_info.json)
in the combined pipeline.

> **Note:** Any column related to `autoTrain` can be disregarded (per meeting with
> Alex on June 3rd, 2026).

## Acquisition Container

The NWB `acquisition` container holds four behavior-related time series:

| Acquisition series | Source stream | Notes |
| --- | --- | --- |
| `left_lick_time` | `Behavior/HarpBehavior` `DigitalInputState` (`DI_PORT0`), or `HarpLickometerLeft` `LickState` on rigs with a separate lickometer board | Timestamps where the port reads high (lick contact). |
| `right_lick_time` | `Behavior/HarpBehavior` `DigitalInputState` (`DI_PORT1`), or `HarpLickometerRight` `LickState` on rigs with a separate lickometer board | Timestamps where the port reads high (lick contact). |
| `left_reward_delivery_time` | `Behavior/HarpBehavior` `OutputSet` (`SUPPLY_PORT0`, `Write` messages) | The left valve open timestamp. |
| `right_reward_delivery_time` | `Behavior/HarpBehavior` `OutputSet` (`SUPPLY_PORT1`, `Write` messages) | The right valve open timestamp. |

Earlier mapping used `Response.json` (`SoftwareEvents`) for lick times (where
`Item1` is the time and `Item2` is `left`/`right`) and `TrialOutcome.json`
(filtered on `is_rewarded`, then `left`/`right`) for reward delivery times.
Lick times now come from the Harp lick inputs, and reward delivery
times use the Harp valve open times.

### Reward-delivery annotations

Each reward-delivery timestamp carries a label in the series' `data` field:

| Label | Meaning |
| --- | --- |
| `earned` | On a trial with no free water, the first delivery on the chosen port at or after the go cue. At most one per trial. `is_rewarded` is not consulted: the valve opening is the record that water was delivered. |
| `auto` | On a free-water trial (`is_auto_reward_right` set), the delivery on the watered port closest to the go cue, within 20 ms of it. At most one per trial. Scheduled autowater and the anti-bias intervention share that channel and are **not** split here — `auto_waterL` / `auto_waterR` and `anti_bias_left_water` / `anti_bias_right_water` record the mechanism per trial. |
| `manual_go_cue_aligned` | Manual water the operator requested for the go cue. Each `LeftManualAutoReward` / `RightManualAutoReward` request relabels the next `auto` delivery on its port. |
| `manual` | Every other delivery: water the task did not deliver, such as unaligned manual water. |

Each delivery belongs to the trial whose `TrialOutcome` window contains it, and
each trial's go cue is its hardware go-cue time from the sound card. A trial has
at most one task delivery — one `auto` / `manual_go_cue_aligned` or one
`earned`, never both — and free water is only ever on the watered port.

Manual-water event timestamps are when the operator pressed the button, not
when the water was delivered, so they are used only for ordering: precise timing
compares valve openings with go cues, both hardware times. Unaligned manual water
needs no event at all. The side of a `ManualAutoReward` request comes from the
**stream name**, and each stream exists only when the operator gave water of that
kind, so a session without them is normal.

Two properties of this series are worth stating explicitly, because both differ
from "every time the valve opened":

**Deliveries are matched to trials by containment**, not proximity.
`TrialOutcome` fires at the *end* of a trial, after the reward-consumption and ITI
periods, so trial *i* spans from the previous trial's outcome up to its own, and
a delivery belongs to the first trial whose outcome it precedes. Matching by the
nearest `Response` was used previously and is unsound: on an ignore trial the
response waits out the deadline while autowater lands at the go cue, so the
previous trial's response can be nearer.

**The series records every valve opening**: nothing is filtered out, so a
delivery on a trial reporting `is_rewarded=False` is still annotated. A
free-water trial never also gets an `earned` delivery — matching
`rewarded_historyL` / `rewarded_historyR`, which are `False` on both sides for
such trials — so any other opening on it is `manual`. The series is a water
record rather than a reward-trial count, so its length is not expected to equal
`sum(is_rewarded)` over the trials.

## Timing Sources: Hardware vs. Software Times

Every time in the acquisition container and the trials table is in seconds on
the session's Harp clock, but the times come from two kinds of source, and they
are not equally precise:

- **Hardware times** are Harp device events: the device timestamps a physical
  change (a lick contact, a valve opening, a sound starting) when it happens.
  These are precise to about a millisecond and are what physiology data should
  be aligned to.
- **Software times** are `SoftwareEvents` timestamps. The acquisition software
  stamps an event when it processes the event, so it includes software latency.
  Most of these events (the task-period transitions) have no physical
  counterpart in the rig: nothing in the world changes at the moment a
  quiescent period starts. They describe the task's state machine and are
  trial metadata, not alignment events.

Rule of thumb: align to hardware times. Use software times to segment trials or
to order events, not to time neural or physiological responses.

| Column / series | Source | Kind |
| --- | --- | --- |
| `left_lick_time` / `right_lick_time` | Harp lick inputs (`DigitalInputState` or `LickState`) | Hardware |
| `left_reward_delivery_time` / `right_reward_delivery_time` | `HarpBehavior` `OutputSet` (`SUPPLY_PORT0` / `SUPPLY_PORT1`) | Hardware |
| `goCue_start_time` | `HarpSoundCard` `PlaySoundOrFrequency` | Hardware |
| `lickspout_position_x` / `y1` / `y2` / `z` | `HarpManipulator` `AccumulatedSteps` (a sampled position, not an event time; the sample is selected by the software trial window) | Hardware |
| `quiescent_start_time` / `quiescent_stop_time` | `QuiescentPeriod` / `ResponsePeriod` | Software |
| `response_start_time` / `response_stop_time` | `ResponsePeriod` / `RewardConsumptionPeriod` | Software |
| `reward_consumption_start_time` / `reward_consumption_stop_time` | `RewardConsumptionPeriod` / `ItiPeriod` | Software |
| `ITI_start_time` / `ITI_stop_time` | `ItiPeriod` / next `QuiescentPeriod` (`EndSession` on the last trial) | Software |
| `delay_start_time` | `QuiescentPeriod` | Software |
| NWB `start_time` / `stop_time` | `quiescent_start_time` / `ITI_stop_time` | Software |

Notes:

- `response_start_time` and `goCue_start_time` mark the same moment, the go
  cue. The `ResponsePeriod` event lands within about 1.2 ms of the sound card's
  go cue (see [Trial period timing](#trial-period-timing-the-four-period-softwareevents-streams)),
  but `goCue_start_time` is the hardware time and is the one to align to.
- `response_stop_time` is when the software registered the response. The lick
  that caused it is in `left_lick_time` / `right_lick_time`; use that hardware
  time when the timing of the response itself matters.
- Software events also decide which trial a hardware event belongs to: trial
  windows for the go cue and manipulator samples, and `TrialOutcome` windows for
  reward deliveries. The hardware times themselves are written unchanged.
- Manual-water events (`{Left,Right}ManualWater`,
  `{Left,Right}ManualAutoReward`) are software times of the operator's button
  press, used only for ordering. The water itself is timed by the valve opening
  (see [Reward-delivery annotations](#reward-delivery-annotations)).
- Columns not listed here are not times. Durations such as `ITI_duration`,
  `delay_duration` and `response_duration` are configured values from the task
  logic, not measured intervals.

## Trials Table

Columns are grouped by the raw source they map from.

### From `task_logic_input` (under `Logs`, `trial_generator` key)

These columns summarize the trial generator spec that produced each trial. A
flat spec (`CoupledTrialGenerator`, `UncoupledTrialGenerator`) produces every
trial. A `CoupledWarmupTrialGenerator` wraps two specs and switches mid-session:
trials before the switch take `warmup_generator_spec`, the rest
`coupled_generator_spec`. No software event records the switch, so it is found
by replaying the session's `TrialOutcome`s through the library's own warmup
generator and taking the first trial at which its end conditions hold.

Per distribution family: an exponential reports `beta = scale / rate` with
`min` / `max` from its truncation; a uniform reports its own `min` / `max` and
no beta; a scalar reports its value as both `min` and `max`.

| Trials column | Source field |
| --- | --- |
| `ITI_beta`, `ITI_min`, `ITI_max`, `ITI_duration` | `inter_trial_interval_duration`. `ITI_min` is the distribution's scaling `offset` (the sampled value is shifted by it, so the offset is the shortest possible ITI) rather than the truncation minimum. |
| `block_beta`, `block_duration`, `block_min`, `block_max` | `block_length`. For an `UncoupledTrialGenerator`, `block_max` is one below the configured maximum, which accounts for the floor that generator applies to its block-length draw; other generators report the configured maximum as is. A scalar block length reports its value as `block_min` / `block_max` and no `block_beta`. |
| `delay_beta`, `delay_duration`, `delay_min`, `delay_max` | `quiescent_duration`. A scalar delay reports its value as `delay_min` / `delay_max` and no `delay_beta`. |

### From `TrialMetrics.json` (`SoftwareEvents` stream)

| Trials column | Mapping |
| --- | --- |
| `side_bias` | Per-trial `bias` field from the `TrialMetrics` event (negative → left bias, positive → right bias). `None` when not recorded. Aligned by position with `TrialOutcome`. |

### From `Response.json` (`SoftwareEvents` stream)

| Trials column | Mapping |
| --- | --- |
| `animal_response` | From the event payload `{ "Item1": <time>, "Item2": <choice> }`. `Item2` `True` → right (`1`), `False` → left (`0`); a missing payload or `None` `Item2` → no response (`2`). |

### From `TrialOutcome.json` (`SoftwareEvents` stream)

> **Note:** For `is_auto_reward_right`, `True` means right and `False`
> means left.

| Trials column | Mapping |
| --- | --- |
| `auto_waterL` / `auto_waterR` | **Scheduled autowater only**: `1` when `trial.metadata.extra.is_autowater` is `True` **and** `is_auto_reward_right` points to that side. `0` otherwise, including when the trial's free water came from the anti-bias algorithm — that is reported by `anti_bias_left_water` / `anti_bias_right_water`. Also `0` for manual go-cue-aligned water, which is not autowater. `is_auto_reward_right` is only the delivery *channel* (free water fired, and to which side); the mechanism comes from the metadata, so the two columns are mutually exclusive. Not gated on `is_rewarded`: the column records what the task did, and free water fires at the go cue regardless of how the animal's own choice resolves. Note this is narrower than the legacy `dynamic-foraging-task` column of the same name, which was the ungated channel ("Autowater given at Left", straight from `B_AutoWaterTrial`) and predates anti-bias water. |
| `anti_bias_left_water` / `anti_bias_right_water` | Boolean. `True` when the anti-bias algorithm delivered a water intervention to that side — i.e. `trial.metadata.extra.is_bias_water_intervention` is `True` **and** `is_auto_reward_right` points to that side (`False` → left, `True` → right). The anti-bias water uses the same auto-response channel as scheduled autowater, so the `is_bias_water_intervention` flag is what distinguishes it and the two columns are mutually exclusive. `False` otherwise, including for manual go-cue-aligned water. Like `auto_water*`, **not** gated on `is_rewarded`: these columns record what the algorithm did, and the intervention fires at the go cue regardless of how the animal's own choice resolves. The reward-delivery series is also ungated, so an intervention on a trial that did not pay out appears in both. |
| `anti_bias_lickspout_movement` | Signed horizontal displacement (mm, positive is rightward) the anti-bias algorithm moved the lickspouts on this trial: `trial.lickspout_offset_delta` when `trial.metadata.extra.is_bias_stage_intervention` is `True`, else `0.0`. |
| `bait_left` / `bait_right` | Boolean, read straight from `trial.metadata.extra.is_left_baited` / `is_right_baited` — the bait state the acquisition software reports for each port. `False` when the trial carries no extra metadata. |
| `response_duration` | `response_deadline_duration`. |
| `reward_consumption_duration` | `Trial -> reward_consumption_duration`. |
| `reward_probabilityL` / `reward_probabilityR` | The **block** probability from `Trial -> metadata -> p_reward_left` / `p_reward_right`. The top-level `trial.p_reward_left` / `p_reward_right` is the per-trial probability, not the block probability, so it is not used here. `None` when the trial or its metadata is missing. |
| `reward_size_left` | `Trial -> reward_size.left` — the reward volume (uL) at the left port. Defaults to `2.0` when not set on the trial. `None` when the trial is missing. |
| `reward_size_right` | `Trial -> reward_size.right` — the reward volume (uL) at the right port. Defaults to `2.0` when not set on the trial. `None` when the trial is missing. |
| `rewarded_historyL` / `rewarded_historyR` | **Earned** reward only: filter `is_rewarded == True`, then on `is_right_choice`. `False` on both sides when `is_auto_reward_right` is set (either side) — that trial's water is free water, reported by `auto_waterL` / `auto_waterR` (scheduled autowater) or `anti_bias_left_water` / `anti_bias_right_water` (anti-bias intervention). This matches the `earned` / `auto` split in the reward-delivery series: per side, `rewarded_history*` equals that series' `earned` count exactly. |

### From `TrialGeneratorSpec.json` (`SoftwareEvents` stream)

| Trials column | Mapping |
| --- | --- |
| `base_reward_probability_sum` | If `type == "CoupledTrialGenerator"`, look at `reward_probability_parameters`. |
| `min_reward_each_block` | `min_block_reward` of the warmup spec (`WarmupTrialGenerator`) for warmup trials; otherwise `0`, since a generator without that field enforces no per-block reward minimum. |

### Trial period timing (the four period `SoftwareEvents` streams)

Each of `QuiescentPeriod.json`, `ResponsePeriod.json`,
`RewardConsumptionPeriod.json`, and `ItiPeriod.json` emits one event per trial at
the **start** of its period, and the periods run back-to-back (the AIND DF v2
trial structure):

```
              go cue                  response         ITI start      next trial
                 |                    registered           |               |
   quiescent     |      response      |  reward consumption |     ITI       | quiescent
|--------------->|------------------->|------------------->|-------------->|---------->
q[i]             r[i]                 c[i]                 iti[i]          q[i+1]
```

So each period's stop time is the next period's start time. All four streams are
aligned with `TrialOutcome` by position (a length mismatch is reported by
`_check_aligned`; a short stream pads with `NaN`).

Verified on
`864253_2026-07-29_11-50-18` (753 trials): all five streams have equal length,
`q[i] < r[i] < c[i] < iti[i] < q[i+1]` holds for every trial, the `SoundCard` go
cue falls within 1.2 ms of `r[i]` on every trial, and the realized period
durations track the configured ones (reward consumption ≈
`reward_consumption_duration`, `iti[i] → q[i+1]` ≈ `ITI_duration`).

| Trials column | Mapping |
| --- | --- |
| `quiescent_start_time` | `QuiescentPeriod` `timestamp`. |
| `quiescent_stop_time` | `ResponsePeriod` `timestamp` (the quiescent period ends where the response period begins). |
| `response_start_time` | `ResponsePeriod` `timestamp`. |
| `response_stop_time` | `RewardConsumptionPeriod` `timestamp`. |
| `reward_consumption_start_time` | `RewardConsumptionPeriod` `timestamp`. |
| `reward_consumption_stop_time` | `ItiPeriod` `timestamp`. |
| `ITI_start_time` | `ItiPeriod` `timestamp`. |
| `ITI_stop_time` | The **next** trial's `QuiescentPeriod` `timestamp`. The last trial has no following quiescent period, so it takes the `EndSession` `timestamp`; `NaN` if that stream is unavailable. |
| `delay_start_time` | `QuiescentPeriod` `timestamp` — the legacy name for `quiescent_start_time` (see the note below). |

There are no `start_time` / `stop_time` trial columns. NWB's `TimeIntervals`
requires a native `start_time` / `stop_time` per trial, so the pipeline derives
the trial extent when writing: `start_time` is `quiescent_start_time` and
`stop_time` is `ITI_stop_time` — which on the last trial is the `EndSession`
timestamp.

> **`delay` means `quiescent`.** The legacy `delay_*` columns describe the
> acquisition software's *quiescence period* — the lick-free interval preceding
> the go cue. `delay_start_time` is therefore the `QuiescentPeriod` timestamp and
> always equals `quiescent_start_time`, and `delay_duration` /
> `delay_beta` / `delay_min` / `delay_max` summarize
> `quiescence_period_duration`. Note `delay_duration` is the *configured*
> duration: each lick restarts the quiescent period, so the realized duration
> (`quiescent_stop_time - quiescent_start_time`) can be longer.

### From `HarpBehavior` (`PulseSupplyPort{0,1}`)

| Trials column | Mapping |
| --- | --- |
| `left_valve_open_time` | `PulseSupplyPort0` `value` (ms -> s). Duration the valve is open. |
| `right_valve_open_time` | `PulseSupplyPort1` `value` (ms -> s). Duration the valve is open. |

The `PulseSupplyPort{0,1}` register holds the valve-open pulse width in
milliseconds — a reward opens the valve for this fixed duration. It is a
per-session configuration value, so the same duration is written to every trial
(converted to seconds). Note: `OutputSet`'s `SUPPLY_PORT` flags are *not* the
reward pulse — they track a sustained left/right state sampled only every few
seconds, far too coarse for the ~tens-of-ms valve pulse.

### From `SoundCard` (`Write` messages)

| Trials column | Mapping |
| --- | --- |
| `goCue_start_time` | `PlaySoundOrFrequency` `Write` message. |

### From `HarpManipulator` `AccumulatedSteps` (+ `metadata/rig`)

| Trials column | Mapping |
| --- | --- |
| `lickspout_position_x` / `y1` / `y2` / `z` | Per-motor cumulative microstep count from the `AccumulatedSteps` stream, converted to millimetres via the rig manipulator calibration (`full_step_to_mm / microstep_resolution`) and left in the manipulator's absolute frame (mm, zero-referenced at the homing position — the same frame as the `InitialManipulatorPosition` / `FinalManipulatorPosition` software events and the rig's `initial_position`), so positions are comparable across sessions: a session's first trial matches its `InitialManipulatorPosition`, which carries over from the previous session's final position unless the lickspouts were repositioned in between. The manipulator is a continuously-sampled hardware value, so — like the go cue — each trial takes the sample within its `[start_time, stop_time)` window nearest the start. `motor{i}` drives `Axis(i + 1)` (X, Y1, Y2, Z). `None` when no sample falls in the trial window. The rig and `AccumulatedSteps` streams are required inputs (`build` raises if either is missing with trials present). |

### From `trainer_state.json` and `acquisition.json` (autoTrain — can be disregarded)

These were mapped during exploration but are no longer in scope:

- `auto_train_curriculum_name` / `auto_train_curriculum_schema_version` —
  `trainer_state.json` (top level).
- `auto_train_engaged` — Boolean flag in `acquisition.json` indicating whether
  the curriculum is running.
- `auto_train_stage` — `stage` in `trainer_state.json` (should always exist).
- `auto_train_stage_overridden` — `True` when `on_curriculum` in
  `acquisition.json` is `False`.

### Not applicable to this task

| Trials column | Mapping |
| --- | --- |
| `reward_random_L` / `reward_random_R` | None — no task component drives these. |

## Changelog

| Date | Change |
| --- | --- |
| 2026-06-17 | `animal_response` now decodes the `Response` event's `{ "Item1": <time>, "Item2": <choice> }` payload via `Item2` (`True` → right `1`, `False` → left `0`, missing/`None` → no response `2`), rather than treating the whole payload as the choice. |
| 2026-06-17 | `auto_waterL` / `auto_waterR` now encode no auto-response (`is_auto_reward_right` is `None`) and missing trials as `0` instead of `NULL`. The columns are non-nullable (`int`, default `0`). |
| 2026-06-20 | Added `reward_size_left` / `reward_size_right` (reward volume in uL) from `task_parameters.reward_size`, and `side_bias` from the per-trial `TrialMetrics` event (`bias` field). |
| 2026-06-20 | `reward_probabilityL` / `reward_probabilityR` now read the block probability from `trial.metadata.p_reward_left` / `p_reward_right` instead of the top-level per-trial `trial.p_reward_left` / `p_reward_right`. |
| 2026-07-22 | `lickspout_position_x` / `y1` / `y2` / `z` now derive from the `HarpManipulator` `AccumulatedSteps` stream (microsteps → mm via the `InputSchemas.Rig` manipulator calibration, `full_step_to_mm / microstep_resolution`), sampled per trial via the closest sample in the `[start_time, stop_time)` window and re-referenced to the session-start position (displacement relative to session start, mm), replacing the static `InitialManipulatorPosition` software event. `Motor{i}` maps to `Axis(i + 1)` (X, Y1, Y2, Z). The rig and `AccumulatedSteps` streams are required when there are trials (`build` raises if either is missing). Column descriptions corrected from `um` to `mm`. |
| 2026-07-24 | `reward_size_left` / `reward_size_right` moved from session-level `task_parameters.reward_size` to per-trial `Trial.reward_size` (fields `.left` / `.right`). The columns are now nullable — `None` when the trial is missing. A missing `TaskLogic` stream no longer raises; session distribution columns are simply null. `min_reward_each_block` moved from `CoupledTrialGenerator` to `CoupledWarmupTrialGenerator`. |
| 2026-07-27 | Added `anti_bias_left_water` / `anti_bias_right_water` (boolean anti-bias water interventions per side) and `anti_bias_lickspout_movement` (mm the anti-bias algorithm shifted the lickspouts) from `TrialOutcome`'s `trial.metadata.extra` (`is_bias_water_intervention` / `is_bias_stage_intervention`), `is_auto_reward_right`, and `lickspout_offset_delta`. These are also overlaid on the QC `side_bias.png` figure. |
| 2026-08-06 | **Breaking:** the trial `start_time` / `stop_time` columns are removed and replaced by one start/stop pair per task period: `quiescent_start_time` / `quiescent_stop_time`, `response_start_time` / `response_stop_time`, `reward_consumption_start_time` / `reward_consumption_stop_time`, and `ITI_start_time` / `ITI_stop_time`, read from the `ResponsePeriod` and `RewardConsumptionPeriod` streams in addition to `QuiescentPeriod` and `ItiPeriod`. Each period event marks its period's start, so each stop is the next period's start; `ITI_stop_time` is the next trial's `QuiescentPeriod` timestamp (`NaN` on the last trial). The two new streams are also checked for positional alignment with `TrialOutcome`. NWB's required native `start_time` / `stop_time` are now derived when writing (`quiescent_start_time` → `ITI_stop_time`, falling back to `ITI_start_time`), so the NWB trials table changes in two ways: the old `start_time` / `stop_time` columns are gone, and the native trial extent now ends at the *end* of the ITI rather than at its start. |
| 2026-08-06 | Confirmed and documented that the legacy `delay_*` columns describe the acquisition software's **quiescence period**: `delay_start_time` is the `QuiescentPeriod` timestamp (always equal to the new `quiescent_start_time`) and `delay_duration` / `delay_beta` / `delay_min` / `delay_max` summarize `quiescence_period_duration`. `delay_duration` is the *configured* duration — each lick restarts the quiescent period, so the realized `quiescent_stop_time - quiescent_start_time` can be longer. Column descriptions updated accordingly. |
| 2026-08-12 | `rewarded_historyL` / `rewarded_historyR` now record **earned** reward only: an auto-reward trial (`is_auto_reward_right` set to either side) is `False` on *both* sides, since `TrialOutcome.is_rewarded` is `True` for autowater too and that water is already reported by `auto_waterL` / `auto_waterR`. This matches the `earned` / `automatic` split used for the NWB reward-delivery annotations. |
| 2026-08-12 | `min_reward_each_block` is now `0` rather than `NULL` when the trial generator exposes no `min_block_reward` — no per-block minimum is a floor of zero, not an unknown. The column is non-nullable (`float`, default `0`). |
| 2026-08-17 | Reward-delivery annotations now match each delivery to its trial by the `Response` software-event timestamp rather than the `TrialOutcome` timestamp. `TrialOutcome` fires at the *end* of a trial (after the reward-consumption and ITI periods), so a delivery could land nearer the *previous* trial's outcome and inherit its `is_auto_reward_right`, flipping `earned` and `auto`. The valve opens within milliseconds of the response, so the response anchors the delivery to its own trial. Verified 0-mismatch against trial-window containment. |
| 2026-08-17 | The reward-delivery series annotates every valve opening; deliveries are no longer filtered on `is_rewarded`. Free water fires at the go cue and the trial then continues normally, so `is_rewarded` describes the outcome of the animal's own choice, not the water — a trial where the task waters one port and the animal earns reward at the other is valid and contributes one `auto` and one `earned` delivery. The series is therefore a complete water record rather than a reward-trial count, and its total is not expected to equal the metadata mapper's `sum(is_rewarded)`. |
| 2026-08-17 | `auto_waterL` / `auto_waterR` now read `trial.metadata.extra.is_autowater` rather than the `is_auto_reward_right` channel, making them **scheduled autowater only** and mutually exclusive with `anti_bias_left_water` / `anti_bias_right_water`. `is_auto_reward_right` says free water fired and on which side but not what kind; the mechanism is in the metadata. Neither column is gated on `is_rewarded`, since both record what the task did. This is narrower than the legacy `dynamic-foraging-task` column of the same name, which was the ungated channel and predates anti-bias water. |
| 2026-08-17 | The reward-delivery labels stay `earned` / `auto` / `manual`: free water is `auto` whatever mechanism produced it, so the series does not split scheduled autowater from anti-bias water. That split lives in the trials table. Consequence: the series' `auto` count tracks the channel while `auto_waterL` / `auto_waterR` track `is_autowater`, so the two are not expected to be equal. |
| 2026-08-20 | `block_max` is now one below `block_length`'s configured maximum, which accounts for the floor applied upstream: a block is a whole number of trials, so the configured bound is never itself reachable. `block_min`, `block_beta`, and the `ITI_*` / `delay_*` bounds are unchanged — those durations are continuous and take no such adjustment. |
| 2026-08-20 | `ITI_min` now reports `inter_trial_interval_duration`'s scaling `offset` instead of its truncation minimum: the sampled ITI is shifted by the offset, so the offset is the shortest ITI the generator can produce. Falls back to the truncation minimum when no scaling parameters are configured. |
| 2026-08-20 | `bait_left` / `bait_right` now read `trial.metadata.extra.is_left_baited` / `is_right_baited` from the acquisition software instead of being re-derived from `p_reward_left` / `p_reward_right` and the `is_auto_reward_right` channel. The software is the authority on bait state, so the two can disagree — notably a port with `p_reward == 1` is no longer assumed baited. `False` when the trial carries no extra metadata. |
| 2026-09-15 | **Breaking:** experimenter water is now read from the four side-specific software-event streams the acquisition software emits (`LeftManualWater` / `RightManualWater`, not aligned to a go cue, and `LeftManualAutoReward` / `RightManualAutoReward`, aligned to it) instead of the single `GiveManualWaterRight` stream whose `data` payload selected the side. The `GiveManualWaterRight` path is removed, not deprecated. A fourth reward-delivery label, `manual_go_cue_aligned`, joins `earned` / `auto` / `manual`. **This fixes a mislabel:** manual auto-rewards fire at the go cue but leave `is_auto_reward_right` unset, so they previously fell through to `earned` — water the animal never worked for, counted as earned. The QC `side_bias.png` behavior raster gains an `L` / `R Manual Water (go cue)` row per side (now 11 rows, y-limits `[-0.8, 1.8]`), drawn dotted where unaligned manual water is dashed. |
| 2026-09-21 | `auto_waterL` / `auto_waterR` and `anti_bias_left_water` / `anti_bias_right_water` are `0` / `False` for manual go-cue-aligned water: it is not autowater, though `TrialOutcome` reports it as such. The `{Left,Right}ManualAutoReward` streams are what distinguish it, matching the `manual_go_cue_aligned` label in the reward-delivery series. Sessions without those streams are unchanged. |
| 2026-09-29 | Reward-delivery labels are now assigned per trial rather than by matching each manual-water event to its nearest valve opening. Those event timestamps are when the operator pressed the button, not when water was delivered, and a `ManualAutoReward` press precedes its water by seconds, so nearest matching often claimed the wrong delivery. Each trial now has at most one task delivery: `auto` at the go cue on the watered port, or `earned` on the chosen port after it. A `ManualAutoReward` request relabels the next `auto` delivery on its port, and every other delivery is `manual`. Validated against a ground-truth session (23/23 deliveries). On 872547_2026-09-17 this changes five labels: trial 207 left becomes `manual_go_cue_aligned`, and four valve openings that were not at a go cue become `manual`. `auto_waterL` for trial 207 becomes `0`. |
| 2026-09-30 | `lickspout_position_x` / `y1` / `y2` / `z` are now **absolute** manipulator coordinates (mm) rather than displacement relative to the session start: the first-sample re-reference is removed. `AccumulatedSteps` is already zero-referenced at the homing position, so the values match `InitialManipulatorPosition` / `FinalManipulatorPosition` and carry over between sessions (verified on subject 872547, 2026-09-21 → 09-29: each session's first trial equals its `InitialManipulatorPosition`, and its last trial equals `FinalManipulatorPosition` and, apart from one repositioning between 09-24 and 09-25, the next session's `InitialManipulatorPosition`). The QC `side_bias.png` lickspout panel still plots position relative to session start, re-referencing to each axis's first recorded value itself. |
| 2026-10-01 | **Breaking:** `aind-behavior-dynamic-foraging` v0.0.3 made `CoupledWarmupTrialGenerator` a wrapper of `warmup_generator_spec` + `coupled_generator_spec` (the warmup switches to the coupled spec mid-session), replacing the `TrialGeneratorCompositeSpec(generators=[...])` layout. The older pin parsed it silently with library defaults, so STAGE_1_WARMUP sessions reported default `block_*` / `ITI_*` / `delay_*` / `base_reward_probability_sum` values. The task-logic columns are now per generator and assigned per trial: warmup trials (before the replayed switch) take the warmup spec's values, the rest the coupled spec's. Scalar distributions now report their value as `min` / `max` (previously null) and no beta. The `block_max` floor adjustment (one below the configured maximum) now applies to `UncoupledTrialGenerator` only; coupled and warmup generators report the configured maximum. A missing `TaskLogic` stream now raises a `ValueError` when there are trials (as `Rig` and `AccumulatedSteps` do) instead of leaving these columns null. Verified on 875711_2026-09-28_13-24-26: switch at trial index 50. |
| 2026-12-22 | Documentation only: added a **Timing Sources** section that classifies every time column and acquisition series as a hardware time (Harp device event: licks, valve openings, go cue, manipulator) or a software time (`SoftwareEvents` stamp: the task-period start/stop columns, `delay_start_time`, the NWB trial `start_time` / `stop_time`), with guidance to align physiology to hardware times only. Corrected the acquisition table's lick source from `Behavior/Lickometer` to the Harp lick inputs actually read (`HarpBehavior` `DigitalInputState` `DIPort0` / `DIPort1` by default, or the `HarpLickometer{Left,Right}` boards). |
| 2026-12-23 | **Breaking (inputs only, no column changes):** moved to `aind-behavior-dynamic-foraging` 0.4.4 (contraqctor 0.7, Harp reader `harp-data`). The rig and task logic now come from `metadata/rig` and `metadata/task` (were `Behavior/InputSchemas/Rig` / `TaskLogic`). Harp message types are `Write` / `Event` / `Read` in a `message_type` column (were `WRITE` / `EVENT` / `READ` in `MessageType`); a register's value is in `value` (e.g. `PulseSupplyPort0`); `AccumulatedSteps` columns are `motor0`..`motor3`. Bit-mask registers are read with one column per flag only while the processing reads them, so the flags are `SUPPLY_PORT0` / `SUPPLY_PORT1` (`OutputSet`) and `DI_PORT0` / `DI_PORT1` (`DigitalInputState`). Verified on two sessions: the trials table and all acquisition series are identical to the previous version. |
