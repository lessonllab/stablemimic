"""Run a StableMimic ONNX graph in a separate ONNX Runtime interpreter."""

from __future__ import annotations

from contextlib import suppress
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np


INPUT_NAMES = ("policy", "gate")
OUTPUT_NAMES = ("action", "gate_weights")
FLOAT = np.dtype("float32")
BATCH_HEADER = struct.Struct("<I")


def _read_exact(stream, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise EOFError(f"ONNX Runtime pipe closed after {len(data)} of {size} expected bytes")
    return data


def _read_array(stream, batch: int, width: int) -> np.ndarray:
    data = _read_exact(stream, batch * width * FLOAT.itemsize)
    return np.frombuffer(data, dtype=FLOAT).reshape(batch, width)


def _io_layout(nodes, names: tuple[str, ...]) -> tuple[list[int], int | None]:
    args = {node.name: node for node in nodes}
    if not all(name in args for name in names):
        raise ValueError(f"Expected ONNX tensor names {names}")
    tensors = [args[name] for name in names]
    if any(node.type != "tensor(float)" or len(node.shape) != 2 or not isinstance(node.shape[1], int)
           or node.shape[1] < 1 for node in tensors):
        raise ValueError(f"Expected rank-2 float32 ONNX tensors of known width for {names}")
    fixed = {node.shape[0] for node in tensors if isinstance(node.shape[0], int)}
    if len(fixed) > 1 or 0 in fixed:
        raise ValueError(f"Inconsistent ONNX batch dimensions for {names}")
    return [node.shape[1] for node in tensors], next(iter(fixed), None)


def _serve(path: Path) -> None:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    inputs, fixed_batch = _io_layout(session.get_inputs(), INPUT_NAMES)
    outputs, _ = _io_layout(session.get_outputs(), OUTPUT_NAMES)
    info = {"version": ort.__version__, "providers": session.get_providers(), "fixed_batch_size": fixed_batch,
            "inputs": inputs, "outputs": outputs, "model_metadata": session.get_modelmeta().custom_metadata_map}
    receive, send = sys.stdin.buffer, sys.stdout.buffer
    send.write(json.dumps(info).encode() + b"\n")
    send.flush()
    while header := receive.read(BATCH_HEADER.size):
        count = BATCH_HEADER.unpack(header)[0]
        batch = fixed_batch or count
        if count < 1 or count % batch:
            raise ValueError(f"Cannot evaluate {count} environments with ONNX batch size {batch}")
        arrays = [_read_array(receive, count, width) for width in inputs]
        predictions = [np.empty((count, width), dtype=FLOAT) for width in outputs]
        for start in range(0, count, batch):
            rows = slice(start, start + batch)
            feeds = {name: value[rows] for name, value in zip(INPUT_NAMES, arrays, strict=True)}
            for out, value in zip(predictions, session.run(list(OUTPUT_NAMES), feeds), strict=True):
                out[rows] = value
        for prediction in predictions:
            send.write(memoryview(prediction).cast("B"))
        send.flush()


class OnnxRuntimeActor:
    def __init__(self, path: Path, python: str):
        self.process = subprocess.Popen([python, "-B", str(Path(__file__).resolve()), str(path.resolve())],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            self.info = json.loads(self.process.stdout.readline())
        except (json.JSONDecodeError, OSError) as exc:
            self.close()
            raise RuntimeError(f"Could not start ONNX Runtime with {python}. Check the worker traceback.") from exc

    def __enter__(self) -> OnnxRuntimeActor:
        return self

    def __exit__(self, *_):
        self.close()

    def close(self) -> None:
        with suppress(BrokenPipeError):
            self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        finally:
            self.process.stdout.close()

    def routing(self, observations):
        import torch

        device = observations["actor"].device
        count = observations["actor"].shape[0]
        arrays = [observations[key].detach().to("cpu", dtype=torch.float32).contiguous().numpy()
                  for key in ("actor", "gate")]
        if any(array.shape != (count, width) for array, width in zip(arrays, self.info["inputs"], strict=True)):
            raise ValueError("Observation shape differs from the ONNX graph inputs")
        send, receive = self.process.stdin, self.process.stdout
        send.write(BATCH_HEADER.pack(count))
        for array in arrays:
            send.write(memoryview(array).cast("B"))
        send.flush()
        return tuple(torch.from_numpy(_read_array(receive, count, width).copy()).to(device)
                     for width in self.info["outputs"])


if __name__ == "__main__":
    _serve(Path(sys.argv[1]))
