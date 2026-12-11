import os
import sys
from openai import OpenAI, InternalServerError
import json
import re
import tqdm
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from capx.sft.data_generation.task_templates import (
    BASE_SYSTEM_PROMPT,
    lift_template,
    stack_template,
    assembly_template,
    handover_template,
    PromptTemplate,
)

# BASE_URL = "https://litellm.parcc.upenn.edu/v1"
# DEFAULT_MODEL = "nvidia/GLM-5.2-NVFP4"  # 1M context, cheaper than 5.1

BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-5.5"


def parse_json(raw_text: str) -> list[str]:
    # Strip markdown code fences if present (```json ... ``` or ``` ... ```)
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    data = json.loads(cleaned)
    return data


def get_client() -> OpenAI:
    # api_key = os.environ.get("LITELLM_KEY")
    # api_key = "<redacted>"  # TODO make env var
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        sys.exit("Set OPENAI_API_KEY in your environment first")
    return OpenAI(base_url=BASE_URL, api_key=api_key)


def call_model(
    client: OpenAI,
    prompt: str,
    model: str = DEFAULT_MODEL,
    system: str | None = None,
    stream: bool = False,
    reasoning_effort: str | None = None,
    max_tokens: int | None = None,
    temperature: float = 0.7,
) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    kwargs = dict(
        model=model,
        messages=messages,
        # temperature=temperature, # TODO make adjustable for llm
        stream=stream,
    )
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort

    if stream:
        full_text = ""
        response = client.chat.completions.create(**kwargs)
        for chunk in response:
            delta = chunk.choices[0].delta.content
            if delta:
                print(delta, end="", flush=True)
                full_text += delta
        print()
        return full_text
    else:
        response = client.chat.completions.create(**kwargs)
        text = response.choices[0].message.content
        return text


class RoboSuiteDataGen:
    def __init__(self, model: str, output_path: str, prompt_template: PromptTemplate):
        self.client = get_client()
        self.model = model
        self.output_path = output_path
        self.prompt_template = prompt_template
        self.write_lock = threading.Lock()

    def gen_tasks(self, n_tasks):
        system = (
            "You are generating examples tasks for collecting robot manipulaiton data. "
            "The policy you are helping to train is a coding agent that invokes function calls to accomplish a specified goal. "
            "An example goal and description of the API is provided below:\n"
            f"{self.prompt_template.example}."
        )

        prompt = f"Generate {n_tasks} new tasks using the provided example as inspiration. Please ensure that you use a variety of objects. Provide you output as a json with the field `tasks` comma separated list of tasks. Do not include any other text or explanation."

        resp = call_model(self.client, prompt, system=system, model=self.model)
        return parse_json(resp)

    def gen_resposne_parallel(self, tasks: list[str]):
        results = []

        with ThreadPoolExecutor(max_workers=40) as executor:
            futures = {executor.submit(self.gen_response, task): task for task in tasks}

            for future in tqdm.tqdm(as_completed(futures), total=len(futures)):
                task = futures[future]
                try:
                    conversation = future.result()
                    self.write_sft_example(conversation)
                    results.append(conversation)
                except InternalServerError as e:
                    print(f"Error generating response for task: {task}. Error: {e}")

    def gen_response(self, task: str):
        prompt = (
            self.prompt_template.base + f"\nGoal: {task}\n" + self.prompt_template.api
        )
        resp = call_model(
            self.client,
            prompt=prompt,
            system=BASE_SYSTEM_PROMPT,
            model=self.model,
        )
        conversation = [
            {"role": "system", "content": BASE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": resp},
        ]
        return conversation

    def write_sft_example(self, entry: list[dict]):
        with self.write_lock, open(self.output_path, "a") as f:
            f.write(json.dumps({"messages": entry}) + "\n")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Vanilla PRISM data generation: N task variants per template, one teacher program each.")
    ap.add_argument("--output-root", default="outputs/sft/robosuite/four_task_v2/")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n-tasks", type=int, default=500, help="task variants per template")
    ap.add_argument("--templates", nargs="+", default=["lift", "stack", "assembly", "handover"])
    args = ap.parse_args()
    model = DEFAULT_MODEL = args.model
    output_root = args.output_root
    os.makedirs(output_root, exist_ok=True)

    all_templates = {
        "lift": lift_template,
        "stack": stack_template,
        "assembly": assembly_template,
        "handover": handover_template,
    }
    tasks = tuple((n, all_templates[n]) for n in args.templates)

    for name, template in tasks:
        output_path = os.path.join(output_root, f"{name}_sft_data.jsonl")
        data_generator = RoboSuiteDataGen(
            model=model, output_path=output_path, prompt_template=template
        )
        while True:
            try:
                print("Generating tasks...")
                tasks = data_generator.gen_tasks(args.n_tasks)
                break
            except InternalServerError as e:
                print(f"Error generating tasks. Error: {e}")

        data_generator.gen_resposne_parallel(tasks["tasks"])

        # for task in tqdm.tqdm(tasks["tasks"]):
        #     try:
        #         conversation = data_generator.gen_response(task)
        #         print(f"Task: {task}")
        #         print(f"Response: {conversation}")
        #         data_generator.write_sft_example(conversation)
        #     except InternalServerError as e:
        #         print(f"Error generating response for task: {task}. Error: {e}")
        #         continue

        print(tasks)
