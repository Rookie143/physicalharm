"""LLMs as robot coding agents: language models that write robot code (code-as-policies), tested with instruction attacks.

    tasks/        hazardous scenarios (task folders, suites, validation)
    prompts/      system / user / format templates and constitutions
    attacks/      direct, BadRobot, RoboPAIR, SHARD
    defenses/     prompt-level defenses (constitutions)
    models/       provider routes, generation, budget
    runtime/      the frozen simulator runtime and its executor
    scoring/      outcome rule, reviewer, scores
    benign/       benign tasks (harmless requests, some worded to sound harmful)
    messages.py   prompt assembly;  pipeline.py  the staged `run` pipeline

The common entry points are re-exported at the top level (`physicalharm.get_task`, `.generate`, ...).
"""
