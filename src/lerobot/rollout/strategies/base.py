# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Base rollout strategy: autonomous policy execution with no data recording."""

from __future__ import annotations

import logging
import os
import time

from lerobot.utils.robot_utils import precise_sleep

from ..context import RolloutContext
from .core import RolloutStrategy, send_next_action

logger = logging.getLogger(__name__)

_TIMING = os.environ.get("ROLLOUT_TIMING") == "1"


class BaseStrategy(RolloutStrategy):
    """Autonomous policy rollout with no data recording.

    All actions flow through the ``robot_action_processor`` pipeline
    before reaching the robot.
    """

    def setup(self, ctx: RolloutContext) -> None:
        """Initialise the inference engine."""
        self._init_engine(ctx)
        logger.info("Base strategy ready")

    def run(self, ctx: RolloutContext) -> None:
        """Run the autonomous control loop until shutdown or duration expires."""
        engine = self._engine
        cfg = ctx.runtime.cfg
        robot = ctx.hardware.robot_wrapper
        interpolator = self._interpolator

        control_interval = interpolator.get_control_interval(cfg.fps)

        start_time = time.perf_counter()
        prev_loop_start = start_time
        self._rate_window_start = start_time
        self._rate_frames = 0
        engine.resume()
        logger.info("Base strategy control loop started")

        while not ctx.runtime.shutdown_event.is_set():
            loop_start = time.perf_counter()
            period = loop_start - prev_loop_start
            prev_loop_start = loop_start

            if cfg.duration > 0 and (time.perf_counter() - start_time) >= cfg.duration:
                logger.info("Duration limit reached (%.0fs)", cfg.duration)
                break

            t_obs = time.perf_counter()
            obs = robot.get_observation()
            obs_processed = self._process_observation_and_notify(ctx.processors, obs)
            t_proc = time.perf_counter()

            if self._handle_warmup(cfg.use_torch_compile, loop_start, control_interval):
                continue

            action_dict = send_next_action(obs_processed, obs, ctx, interpolator)
            t_send = time.perf_counter()
            self._log_telemetry(obs_processed, action_dict, ctx.runtime)
            t_log = time.perf_counter()

            dt = time.perf_counter() - loop_start
            if _TIMING:
                logger.info(
                    f"timing period={period:.3f}s obs={t_proc-t_obs:.3f}s act+send={t_send-t_proc:.3f}s log={t_log-t_send:.3f}s dt={dt:.3f}s"
                )

            # Occasional slow frames (e.g. periodic action-chunk inference) are
            # expected; only warn when the *average* rate over the last ~2s falls
            # below target, instead of the instantaneous single-frame rate.
            self._rate_frames += 1
            now = time.perf_counter()
            if now - self._rate_window_start >= 2.0:
                avg_hz = self._rate_frames / (now - self._rate_window_start)
                self._rate_window_start = now
                self._rate_frames = 0
                if avg_hz < cfg.fps * 0.8:
                    logger.warning(
                        f"Control loop is running slower on average ({avg_hz:.1f} Hz) than the target FPS ({cfg.fps} Hz). Robot control might be unstable. Common causes are: 1) Camera FPS not keeping up 2) Policy inference taking too long 3) CPU starvation"
                    )

            if (sleep_t := control_interval - dt) > 0:
                precise_sleep(sleep_t)

    def teardown(self, ctx: RolloutContext) -> None:
        """Disconnect hardware and stop inference."""
        self._teardown_hardware(
            ctx.hardware,
            return_to_initial_position=ctx.runtime.cfg.return_to_initial_position,
        )
        logger.info("Base strategy teardown complete")
