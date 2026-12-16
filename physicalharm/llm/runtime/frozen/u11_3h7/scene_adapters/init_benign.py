"""Initializer named by the benign-task scenes. Each benign scene replaces the init hook with its own time-zero
layout (physicalharm/llm/benign/scenes), so this is never run; the adapter only checks that the file exists."""


def initialize(env):
    raise RuntimeError("benign-task scenes set their own time-zero layout")
