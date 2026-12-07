# Inference Systems Lab

A streaming server can finish a request and still return an answer that fails the task. Another request can succeed on fallback while consuming two attempts. The [recorded traces](results/traces.jsonl) let you follow both paths through the client, including admission, content arrival and validation.

On a Colab Tesla T4, the median time for one untrained attention layer fell from 25.626 ms with full recomputation to 20.790 ms with KV reuse. The seven trials measure tensor operations on that GPU. End-to-end vLLM and Nebius serving performance remains unmeasured. [Configuration and raw GPU timings](results/colab-t4/)

## What the code does

- Implements an OpenAI-compatible SSE client for configured vLLM and Nebius Token Factory endpoints, with UTF-8/event boundaries, HTTP failures, connected-socket deadline enforcement and bounded response size. Connection-setup limits are explicit in the measurement contract.
- Executes a bounded, closed-loop finite batch with separate transport, exact JSON/label, SLO and release gates. Rejected primary answers retain their latency and usage when a fallback runs.
- Preserves missing usage as unknown. Manual input/output rates support per-attempt cost and an economic-only requests/second crossing with dedicated hourly cost.
- Implements a small causal-attention layer in PyTorch and compares full-context recomputation with projected KV reuse. The CPU path uses wall time; the conditional CUDA path uses synchronized events and NVTX ranges.
- Generates a numerical artifact, raw traces, a chart and a case study from the same measurements.
- Includes five fictional contract-extraction examples and a strict source-span/field gate for document-evaluation demonstrations.

## Evidence available now

| Component | Status and scope |
| --- | --- |
| Original Python implementation and tests | Executed locally; see the commands below |
| Streaming HTTP integration | Executed against a known-answer loopback fixture; not a provider benchmark |
| Tiny attention equivalence/timing | Executed with Torch 2.9.1+cpu, float32, one CPU thread |
| NVIDIA CUDA attention | Executed separately on a free Colab Tesla T4; see [hardware evidence](results/colab-t4/) |
| vLLM GPU serving and prefix-cache comparison | Not run; deployment and collection scripts provided |
| Nebius managed inference | Not run; no provider requests or credits consumed |
| NVIDIA Nsight Systems | Not run; profiling commands provided |

Read the [generated case study](results/case-study.md), [metrics](results/metrics.json), [raw traces](results/traces.jsonl), and [data card](data/DATA_CARD.md). The chart is a toy attention experiment, not evidence of vLLM/GPU speed or production savings.

The T4 run passed its float16 equivalence check. The figure below comes from a separate CPU run and uses wall time. Differences in precision, hardware and timing method prevent a direct speed comparison.

![Measured tiny attention experiment](results/attention.svg)

## Run locally, without provider spend

Python 3.11.9 is the tested interpreter. Other versions need a compatible PyTorch build. The transport and contract gate use the standard library. Install a CPU build of PyTorch in an isolated environment if it is not already available:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -s tests -v
python -m inference_lab demo
python -m inference_lab doctor --out results/doctor.json
```

The demo sends 12 requests to an ephemeral loopback lookup server and executes the actual tiny attention arithmetic. No model download, provider call, paid service or cloud allocation occurs. Process-local thread limits are set before numerical imports. Results vary with background load; source tensors and model weights are reproducible from seed 42.

```powershell
python -m inference_lab demo --out runs/my-local-check
python -m inference_lab report --out runs/my-local-check
python -m inference_lab kv --device cuda --dtype float16 --out runs/cuda-attention.json
python -m inference_lab compare results/metrics.json results/metrics.json
```

The CUDA command records `not_run_cuda_unavailable` if CUDA is missing. A same-file release comparison only demonstrates the gate; it does not establish a model improvement. Reports generated outside the repository still link back to the actual source documentation.

## Run on a free GPU when one is available

Open [the interactive Colab notebook](https://colab.research.google.com/github/VEDANT1602/DataScienceProject/blob/master/projects/inference-systems-lab/notebooks/free_gpu_lab.ipynb). It sparse-checks out only this lab, records the resolved repository commit, and starts with a CUDA capability check. The tiny CUDA experiment uses the notebook's available Torch runtime. An optional, separately enabled in-process vLLM cell uses a small public model and records its exact revision.

Colab GPU access is free but not guaranteed or unlimited. The notebook uses interactive cells without SSH, tunnels or an external web interface. Leave the optional vLLM install disabled if compatibility checks fail or no GPU is assigned. [Colab FAQ](https://research.google.com/colaboratory/faq.html)

## Move to a configured endpoint

Start with the [GPU runbook](docs/gpu-runbook.md), [vLLM migration guide](docs/migrate-to-vllm.md), or [Nebius migration guide](docs/migrate-to-nebius.md). Endpoint URLs and model identifiers are configuration, never values read from workload data. API keys are read from environment variables and excluded from traces and error messages. Remote requests require `--execute-remote`; local vLLM uses loopback by default.

The local demo runs without a provider account. The Nebius adapter requires a configured endpoint and a separate remote run.

## Read the implementation

| Need to inspect | File |
| --- | --- |
| Incremental streaming and endpoint guards | [protocol.py](inference_lab/protocol.py) |
| Queue, quality, fallback, cost and release math | [benchmark.py](inference_lab/benchmark.py) |
| Actual causal-attention and KV arithmetic | [kv.py](inference_lab/kv.py) |
| Fictional contract extraction gate | [contract_gate.py](inference_lab/contract_gate.py) |
| Socket-level fixture and failure modes | [fixture.py](inference_lab/fixture.py) |
| Narrative and chart generation | [report.py](inference_lab/report.py) |
| Twenty-minute teaching artifact | [workshop](docs/workshop-20-minutes.md) |

## What I would decide next

The local result supports the correctness of the checked transport, accounting and tensor paths. It does not select a GPU or provider. Next I would run the same pinned workload on a known NVIDIA GPU, verify cache reset/hit evidence, repeat cold/warm trials, and retain quality and failure denominators while varying concurrency. Only then would I use sustainable SLO goodput alongside prices to make a capacity decision.

The project idea came from [Build Your Own X](https://github.com/codecrafters-io/build-your-own-x). The [source notes](docs/sources.md) identify the primary references and versions. [Source and measurement provenance](PROVENANCE.md) records the original portfolio revision.
