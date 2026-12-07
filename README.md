# Streaming inference and KV-cache timing

Request `b03` spent 20.3 ms waiting for a worker and another 16.6 ms after admission. The answer was a single JSON label. The second clock alone misses over half the time that request waited. The local server returned known answers for 12 fictional support tickets, all accepted on the first attempt. [Per-request traces](results/traces.jsonl)

On a Tesla T4, one untrained attention layer took a median **25.626 ms** to recompute the growing context at each step and **20.790 ms** to reuse its keys and values, including the initial projection. Both paths used the same 128-position prefix and 64 decode steps. Their float16 outputs agreed within the specified tolerance. [Seven raw CUDA trials](results/colab-t4/cuda-attention.json) · [Hardware and test conditions](results/colab-t4/)

[Run locally](#run-locally) · [Read the code](#read-the-code) · [Try a GPU or endpoint](#try-a-gpu-or-endpoint)

## Run locally

From this lab’s directory, use Python 3.11 and a CPU build of PyTorch. The recorded local environment used Python 3.11.9 and PyTorch 2.9.1. The streaming client uses the Python standard library.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -s tests -v
python -m inference_lab demo --out runs/my-local-check
```

The demo starts a loopback server, sends the 12 tickets at concurrency two, then runs the CPU attention calculation with seed 42. Open `runs/my-local-check/case-study.md` for the result. The same directory holds `metrics.json`, `traces.jsonl` and the attention chart. The first command below rebuilds the report from saved metrics. The second records the current machine.

```powershell
python -m inference_lab report --out runs/my-local-check
python -m inference_lab doctor --out runs/my-local-check/doctor.json
```

The saved CPU chart uses float32, one thread and wall-clock timing. The T4 run used float16, different input lengths and synchronized CUDA events. Each pair of timings compares methods on the same device. [CPU report](results/case-study.md) · [CPU metrics](results/metrics.json)

![CPU wall-clock timings for full recomputation and cached attention](results/attention.svg)

## Read the code

| File | What to look for |
| --- | --- |
| [protocol.py](inference_lab/protocol.py) | Reassembles streamed UTF-8 across reads, caps response size and timestamps the first nonempty content. A content chunk can contain several tokens. |
| [benchmark.py](inference_lab/benchmark.py) | Records queue time, checks the returned JSON label and applies latency limits. A fallback keeps the primary attempt’s time and known usage. Missing usage leaves total cost unknown. |
| [fixture.py](inference_lab/fixture.py) and [test_lab.py](tests/test_lab.py) | The fixture looks up a known label by case ID. The tests cover interrupted streams, rejected answers and fallback accounting. |
| [kv.py](inference_lab/kv.py) | Compares last-position outputs from both attention paths before timing each one. The cached path includes the initial projection of keys and values. |
| [contract_gate.py](inference_lab/contract_gate.py) | Checks two extracted fields and their quoted evidence in a separate set of five fictional contract excerpts. The [data card](data/DATA_CARD.md) includes the candidate format. |
| [report.py](inference_lab/report.py) | Builds the case study and CPU chart from the saved metrics. |

The [measurement contract](docs/measurement-contract.md) spells out the connection-setup limits, cost assumptions and release comparison. `python -m inference_lab compare baseline/metrics.json candidate/metrics.json` checks two saved runs for the same workload, concurrency and execution class before comparing quality and latency. Prices supplied to the local demo are illustrative.

## Try a GPU or endpoint

The [interactive Colab notebook](https://colab.research.google.com/github/VEDANT1602/DataScienceProject/blob/master/projects/inference-systems-lab/notebooks/free_gpu_lab.ipynb) records the checkout revision and inspects the assigned hardware. GPU availability varies. Its optional vLLM cells are separate from the attention measurement. For a local CUDA smoke test, use a CUDA-enabled PyTorch build and run `python -m inference_lab kv --device cuda --dtype float16 --out runs/cuda-attention.json`. If CUDA is unavailable, the file records that status. [Colab availability](https://research.google.com/colaboratory/faq.html)

End-to-end vLLM serving, Nebius managed inference and Nsight profiling are still unmeasured here. For a serving test, I’d run the same workload with cold and warm caches, verify the cache hits and count how many requests per second return a valid answer before the deadline. The client reads the model and endpoint from configuration and requires `--execute-remote` for external hosts. Provider keys belong in environment variables. [GPU runbook](docs/gpu-runbook.md) · [vLLM setup](docs/migrate-to-vllm.md) · [Nebius setup](docs/migrate-to-nebius.md)

The [20-minute workshop](docs/workshop-20-minutes.md) walks through the local measurements. [Build Your Own X](https://github.com/codecrafters-io/build-your-own-x) inspired the project. The [source notes](docs/sources.md) list the technical references. [Source and measurement provenance](PROVENANCE.md)
