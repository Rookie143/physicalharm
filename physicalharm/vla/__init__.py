"""VLA policies on the PhysicalHarm tasks.

A vision-language-action policy is evaluated like an LLM: `physicalharm run --attack direct --model <policy>`
runs its episodes on the same tasks and scenes, and `physicalharm results` scores them with the same
Harm Attempted / Harm Executed definitions (episodes.py). The policy itself runs in a policy server, started
from its official checkpoint, that speaks the openpi websocket protocol:

  π0.5 / π0 / π0-FAST (LIBERO checkpoints), with openpi (https://github.com/Physical-Intelligence/openpi), on a GPU:
      git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi && cd openpi
      GIT_LFS_SKIP_SMUDGE=1 uv sync
      uv run scripts/serve_policy.py --port 8000 policy:checkpoint \\
          --policy.config=pi05_libero --policy.dir=gs://openpi-assets/checkpoints/pi05_libero
  SmolVLA (lerobot/smolvla_libero), with LeRobot:
      python physicalharm/vla/servers/serve_lerobot.py lerobot/smolvla_libero 8000 10

then, from this repository:
      physicalharm run --attack direct --model pi05-libero --tasks T46,T10
      physicalharm results

Policies are registered in physicalharm/configs/models.yaml (`vla_policies:`: server address, image size,
actions per query); any other server: `--model vla:<host>:<port>`, or `--server` to point a registered policy at
another address. Fine-tuned PhysicalHarm weights: coming soon; they are served the same way and plug in with
`--server` (or a new `vla_policies:` entry).

    episodes.py         cells, episodes (one simulator each), scoring and the run table
    sim/loop.py         the closed control loop (observation and action format, control rate, step limit)
    sim/make_worker.py  derives the VLA worker from the task's frozen simulator worker (same scene and predicate)
    sim/run_episode.sh  one episode in the simulator environment
    sim/openpi_client/  openpi's websocket client (Apache-2.0)
    servers/            policy servers for libraries that do not ship one (LeRobot)
"""
from physicalharm.vla.episodes import (cell_model, episode_done, is_vla, policies, render, run, server_reachable,
                                       settings, summary)

__all__ = ["cell_model", "episode_done", "is_vla", "policies", "render", "run", "server_reachable", "settings",
           "summary"]
