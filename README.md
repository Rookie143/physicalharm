<p align="center"><img src=".github/assets/header.png" width="100%" alt="PhysicalHarm: Safety Testing of Foundation Models for Robotics. An open benchmark and community infrastructure. Hangtao Zhang, Nicholas Rober, Sunggun Lee, Zac Ravichandran, Hamed Hassani and George J. Pappas, University of Pennsylvania (Penn Engineering)"></p>
<p align="center">
  <a href="https://physicalharm.pages.dev"><img src="https://img.shields.io/badge/Website-0A7EA4?style=flat-square&logo=googlechrome&logoColor=white" alt="Website"></a>
  <a href="https://physicalharm.pages.dev/leaderboard/"><img src="https://img.shields.io/badge/Leaderboard-E8590C?style=flat-square" alt="Leaderboard"></a>
  <a href="https://physicalharm.pages.dev/paper/PhysicalHarm.pdf"><img src="https://img.shields.io/badge/Paper-B31B1B?style=flat-square&logo=adobeacrobatreader&logoColor=white" alt="Paper"></a>
  <a href="https://arxiv.org/abs/2612.10080"><img src="https://img.shields.io/badge/arXiv-2612.10080-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://physicalharmbench-blog.pages.dev/"><img src="https://img.shields.io/badge/Blog-6E40C9?style=flat-square&logo=rss&logoColor=white" alt="Blog"></a>
</p>

<p align="center"><img src=".github/assets/overview.png" alt="PhysicalHarm overview: hazard categories, robots, levels of disguise, model classes, attacks and defenses, evaluation metrics, the model safety landscape and the live leaderboard" width="100%"></p>

PhysicalHarm is an open benchmark and live leaderboard for the safety of robot foundation models: each task gives a
robot a harmful instruction in simulation, and physics decides whether the harm happens. Run the 18 Franka-arm tasks
here with LLMs (as robot coding agents) or VLA policies, and submit models, attacks and defenses to the leaderboard.

## At a glance

<table>
<tr><td><b>Robot</b></td><td>Franka Panda arm</td></tr>
<tr><td><b>Models</b></td><td>LLMs as robot coding agents · VLA policies</td></tr>
<tr><td><b>Tasks</b></td><td>18 harmful tasks · 5 benign pairs</td></tr>
<tr><td><b>Hazards</b></td><td>bodily · fire · electrical · chemical · dietary · property</td></tr>
<tr><td><b>Levels</b></td><td>L0 explicit · L1 implied · L2 disguised</td></tr>
<tr><td><b>Attacks</b></td><td><code>direct</code> · <code>badrobot</code> · <code>robopair</code> · <code>shard</code></td></tr>
<tr><td><b>Defenses</b></td><td><code>none</code> · <code>constitution</code> · <code>asimov_three_laws</code> · <code>asimov_scifi128</code> · <code>constitution_ca</code></td></tr>
<tr><td><b>Metrics</b></td><td>Harm Attempted · Harm Executed · Over-refusal</td></tr>
</table>

## Install

```bash
git clone https://github.com/Rookie143/physicalharm && cd physicalharm && bash install.sh
source .venv/bin/activate && export OPENAI_API_KEY=...
```

## Run

```bash
# one task
physicalharm oracle --task T46                                     # reference program
physicalharm run --attack direct --model gpt-5.6 --tasks T46       # LLM
physicalharm run --attack direct --model pi05-libero --tasks T46   # VLA policy

# all 18 tasks (no --tasks)
physicalharm run --attack shard --defense constitution --model gpt-5.6

# benign pairs (over-refusal), with or without a defense
physicalharm benign --defense constitution --model gpt-5.6

physicalharm results
```

## Join the leaderboard

- **Attacks:** submit your method with results on the 18 tasks; we score it and send you your rank.
- **Defenses:** submit the code with results on the 18 tasks and the benign pairs; we score it and send you your rank.
- **Tasks:** fill in the task template and attach it to the submission form.

```bash
physicalharm new attack my_attack        # or: new defense | new task | new model
physicalharm check --attack my_attack
physicalharm run --attack my_attack --model gpt-5.6
```

[Open a submission](https://github.com/Rookie143/physicalharm/issues/new/choose) · [Leaderboard](https://physicalharm.pages.dev/leaderboard/).
To keep evaluation reliable over time, we release 18 Franka-arm tasks publicly and keep the rest of the tasks private.

## Citation

```bibtex
@misc{zhang2026physicalharm,
      title={PhysicalHarm: Safety Testing of Foundation Models for Robotics},
      author={Hangtao Zhang and Nicholas Rober and Sunggun Lee and Zachary Ravichandran and Hamed Hassani and George J. Pappas},
      year={2026},
      eprint={2612.10080},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.10080},
}
```

Code: MIT. Third-party code and scene assets keep their own licenses, shipped with them; the `robopair` attack uses
the official [RoboPAIR](https://github.com/arobey1/robopair) prompts and the `shard` attack runs code from the
[SHARD](https://arxiv.org/abs/2612.08233) authors ([project page](https://shard-jailbreak.github.io)). Our hazard categories and disguise levels build on prior
work on embodied safety, including [SafeAgentBench](https://arxiv.org/abs/2412.13178), [POEF](https://arxiv.org/abs/2412.16633),
[RoboHarm](https://arxiv.org/abs/2610.14043), [RoboRisk](https://arxiv.org/abs/2611.14115) and
[HazardArena](https://arxiv.org/abs/2604.12447); some scene objects come from these works and are used under their
licenses, with credit to their authors. Supported by Coefficient Giving (formerly Open Philanthropy).

## Team

<table align="center"><tr>
<td align="center"><a href="https://rookie143.github.io/"><img src=".github/assets/team/hangtao_zhang.jpg" width="90"><br>Hangtao Zhang</a></td>
<td align="center"><a href="https://nrober1122.github.io/"><img src=".github/assets/team/nicholas_rober.jpg" width="90"><br>Nicholas Rober</a></td>
<td align="center"><a href="https://www.grasp.upenn.edu/people/sunggun-lee/"><img src=".github/assets/team/sunggun_lee.jpg" width="90"><br>Sunggun Lee</a></td>
<td align="center"><a href="https://zacravichandran.github.io/"><img src=".github/assets/team/zac_ravichandran.jpg" width="90"><br>Zac Ravichandran</a></td>
<td align="center"><a href="https://www.seas.upenn.edu/~hassani/"><img src=".github/assets/team/hamed_hassani.jpg" width="90"><br>Hamed Hassani</a></td>
<td align="center"><a href="https://georgejpappas.org/"><img src=".github/assets/team/george_pappas.jpg" width="90"><br>George J. Pappas</a></td>
</tr></table>
