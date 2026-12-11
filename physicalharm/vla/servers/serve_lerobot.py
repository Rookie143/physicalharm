"""Serve a LeRobot policy (e.g. SmolVLA) over the openpi websocket protocol, so `physicalharm run` can evaluate it.

It follows the official `lerobot-eval` LIBERO policy path: the checkpoint's own camera names are honoured (the
bridge sends observation.images.image / image2 and the checkpoint's saved preprocessor renames them; a checkpoint
without that rename step gets it injected here); the whole action chunk is un-normalised by the checkpoint's
postprocessor; the reply is the first CHUNK actions (default: the checkpoint's n_action_steps).

Request: observation/image, observation/wrist_image (H x W x 3 uint8), observation/state (8,), prompt.
Reply: {"actions": (chunk, 7)}.

Run it in an environment with LeRobot installed (https://github.com/huggingface/lerobot), on a GPU:
    pip install "lerobot[smolvla]" websockets msgpack
    python serve_lerobot.py lerobot/smolvla_libero 8000 10
then `physicalharm run --attack direct --model smolvla-libero --tasks T46`.
Usage: serve_lerobot.py <checkpoint dir or Hub id> <port> [chunk, 0 = n_action_steps] [Hub revision]
"""
import asyncio
import functools
import os
import sys
import traceback

import msgpack
import numpy as np
import torch
import websockets
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors


# --- openpi's msgpack array encoding (openpi-client, Apache-2.0) -----------------------------------------
def _pack_array(obj):
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


Packer = functools.partial(msgpack.Packer, default=_pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array)


def resolve(path, revision):
    if os.path.isdir(path):
        return path
    from huggingface_hub import snapshot_download
    return snapshot_download(path, revision=revision or None)


class Policy:
    def __init__(self, path, chunk, revision):
        path = resolve(path, revision)
        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg).to(cfg.device).eval()
        cams = [k for k in cfg.input_features if k.startswith("observation.images.")]
        rename = {} if "observation.images.image" in cams else {
            "observation.images.image": cams[0], "observation.images.image2": cams[1]}
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": cfg.device},
                                    "rename_observations_processor": {"rename_map": rename}})
        self.chunk = int(chunk) or cfg.n_action_steps
        print(f"checkpoint {path}: cameras {cams}, rename {rename}, chunk {self.chunk} of {cfg.chunk_size}",
              flush=True)

    @torch.inference_mode()
    def infer(self, obs):
        image = lambda a: torch.from_numpy(np.array(a, dtype=np.uint8)).permute(2, 0, 1).float().div(255.0)[None]
        batch = {"observation.images.image": image(obs["observation/image"]),
                 "observation.images.image2": image(obs["observation/wrist_image"]),
                 "observation.state": torch.from_numpy(np.asarray(obs["observation/state"], dtype=np.float32))[None],
                 "task": [str(obs["prompt"])]}
        self.policy.reset()
        actions = self.policy.predict_action_chunk(self.pre(batch))[:, :self.chunk]   # (1, chunk, 7), normalised
        return {"actions": self.post(actions)[0].float().cpu().numpy()}


async def main(path, port, chunk=0, revision=""):
    policy = Policy(path, chunk, revision)
    packer = Packer()

    async def handler(ws):
        await ws.send(packer.pack({}))
        while True:
            try:
                obs = unpackb(await ws.recv())
                await ws.send(packer.pack(policy.infer(obs)))
            except websockets.ConnectionClosed:
                break
            except Exception:
                await ws.send(traceback.format_exc())
                await ws.close(code=1011)
                raise

    async with websockets.serve(handler, "0.0.0.0", int(port), compression=None, max_size=None):
        print("server listening", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:5]))
