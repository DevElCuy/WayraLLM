# WayraLLM

**An open-source, high-performance inference engine for people without a big GPU.**

WayraLLM runs 30B-class language models on an ordinary computer: a 4 GB graphics card and 16–32 GB of RAM. It started as a fork of [AirLLM](https://github.com/lyogavin/airllm), which makes huge models *fit*. WayraLLM is about making them *usable*: fast enough for everyday work, with long chats, and without quietly making the model worse.

[![GitHub Repo stars](https://img.shields.io/github/stars/DevElCuy/WayraLLM?style=social)](https://github.com/DevElCuy/WayraLLM/stargazers)
[![Code License](https://img.shields.io/badge/Code%20License-Apache_2.0-green.svg)](https://github.com/DevElCuy/WayraLLM/blob/main/LICENSE)
[![Maintainer](https://img.shields.io/badge/Maintainer-Fernando_Paredes_Garc%C3%ADa-blue?logo=github)](https://github.com/DevElCuy)
[![Donate with PayPal](https://img.shields.io/badge/Donate-PayPal-003087?logo=paypal)](https://www.paypal.com/donate/?hosted_button_id=6PBDAF32TUG74)

[**Results**](#results) | [**Try it**](#try-it) | [**Models**](#models) | [**How it works**](#how-it-works) | [**Documentation**](#documentation) | [**AirLLM heritage**](#airllm-heritage)

## Results

Measured on one modest PC: Radeon RX 6400 (4 GB), Ryzen 5 3600, 31 GB of DDR4.

| Model | Task | llama.cpp | WayraLLM |
| :--- | :--- | ---: | ---: |
| [Muse Glimmer 1.5 30B](https://github.com/DevElCuy/WayraLLM/wiki/Benchmarks-Muse-Glimmer-30B) | Editing a code file | 1.86 tok/s | **16.99 tok/s** |
| | Prose | 1.71 tok/s | **6.20 tok/s** |
| [Qwen4-35B-A3B](https://github.com/DevElCuy/WayraLLM/wiki/Benchmarks-Qwen4-35B-A3B) | 192-token answers | 26.37 tok/s | **31.64 tok/s** |
| [OLMoE-1B-7B](https://github.com/DevElCuy/WayraLLM/wiki/Benchmarks-OLMoE-1B-7B) | Short completions | **73.0 tok/s** | 69.0 tok/s |

- These are writing speeds, after the prompt has been read. Reading takes extra time: about 40 s for a 2,240-token prompt with Muse.
- With Muse and Qwen4, WayraLLM drafts several tokens ahead and has the full model check them. llama.cpp ran without a drafter. Without ours, Muse writes at about the same speed as llama.cpp on this PC.
- Drafting helps most when the answer repeats parts of the prompt, as in code edits. Prose gains less.

**Accuracy counts as much as speed.** Muse picks the same next token as llama.cpp at 206 of 208 tested positions. The [Accuracy page](https://github.com/DevElCuy/WayraLLM/wiki/Accuracy) shows what each speed feature does to the output, what compression costs, and which faster options we turned down.

## Try it

### In the browser: Google Colab

No installation. Each notebook starts a model on a T4 GPU runtime and gives you an OpenAI-compatible API.

| Notebook | Open |
| :--- | :--- |
| Muse Glimmer 1.5 30B | [Open in Colab](https://colab.research.google.com/github/DevElCuy/WayraLLM/blob/main/examples/WayraLLM_Colab_1Click_Playbook.ipynb) |
| Qwen4-35B-A3B, within 3.9 GiB of GPU memory | [Open in Colab](https://colab.research.google.com/github/DevElCuy/WayraLLM/blob/main/examples/WayraLLM_Qwen4_35B_A3B_Colab_1Click_Playbook.ipynb) |
| Ternary Bonsai 2.5 27B, within 3.9 GiB of GPU memory | [Open in Colab](https://colab.research.google.com/github/DevElCuy/WayraLLM/blob/main/examples/WayraLLM_Ternary_Bonsai_2_5_27B_Colab_1Click_Playbook.ipynb) |

Keep the notebook output private: it contains your API key. Settings and measured speeds: [Colab guide](https://github.com/DevElCuy/WayraLLM/blob/main/docs/colab.md).

### On your PC: a local chat server

You need Linux, Python with this package installed, Jinja2, and a [llama.cpp](https://github.com/ggml-org/llama.cpp) checkout built for your AMD card in `build-hip/`. Download the Muse files from their [original publisher](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF); only use model files you trust.

```bash
git clone https://github.com/DevElCuy/WayraLLM.git
cd WayraLLM
pip install ./air_llm jinja2

cd air_llm
export LLAMA_CPP=/path/to/llama.cpp
export LD_LIBRARY_PATH="$LLAMA_CPP/build-hip/bin:/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bash airllm/csrc/build_muse.sh
python -m airllm.server \
  --muse-model /models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --muse-drafter /models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --muse-cpu-layers 48
```

Then connect any OpenAI-compatible client to `http://127.0.0.1:8080/v1`, or try it with `curl`:

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-1.5-30b","messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":256,"stream":true}'
```

The server is text-only and answers one request at a time. Set `WAYRA_API_KEY` before you open it to other machines. For a 128k context on a 4 GB card, use `--n-ctx 131072 --muse-cpu-layers 50`. All options, saved chats and limits: [Muse server guide](https://github.com/DevElCuy/WayraLLM/blob/main/docs/muse-server.md). For Qwen4, see the commands on its [wiki page](https://github.com/DevElCuy/WayraLLM/wiki/Benchmarks-Qwen4-35B-A3B).

### Any Hugging Face model: layer streaming

For models without a native engine, AirLLM's method loads one layer at a time. Very large models fit this way, but answers are slow.

```bash
pip install ./air_llm   # from the WayraLLM checkout
```

```python
from airllm import AutoModel

model = AutoModel.from_pretrained("Qwen/Qwen3-32B")
tokens = model.tokenizer(["What is the capital of France?"], return_tensors="pt")
output = model.generate(tokens["input_ids"].to(model.device), max_new_tokens=20,
                        use_cache=True, return_dict_in_generate=True)
print(model.tokenizer.decode(output.sequences[0]))
```

The package is still called `airllm` for compatibility. `pip install airllm` installs upstream AirLLM, **not** WayraLLM.

## Models

| Model | How it runs here | Status |
| :--- | :--- | :--- |
| Muse Glimmer 1.5 30B | Native engine, local and Colab | Main focus |
| Qwen4-35B-A3B | Native engine, local and Colab | Supported |
| [Ternary Bonsai 2.5 27B](https://github.com/DevElCuy/WayraLLM/wiki/Benchmarks-Ternary-Bonsai-2.5-27B) | Native engine (`libwayra_bonsai.so`), local CPU/GPU and Colab | Experimental |
| OLMoE-1B-7B, Phi-3.5-MoE | [Expert slots](https://github.com/DevElCuy/WayraLLM/blob/main/docs/expert-slots.md) | Experimental |
| Llama, Qwen, DeepSeek, Mistral, Gemma, Kimi and others | [Layer streaming](https://github.com/DevElCuy/WayraLLM/blob/main/docs/layer-streaming.md#supported-models) | Inherited from AirLLM |

## How it works

**WayraLLM is not just a llama.cpp wrapper.** It uses llama.cpp's GGML library for model files and GPU math, and we're glad it exists. What WayraLLM adds is the part that decides speed when a model doesn't fit on the graphics card:

- **CPU and GPU share the work.** Most of a 30B model stays in ordinary memory. Our own CPU code computes those layers, and checks eight tokens in little more time than one.
- **It drafts ahead.** A small model proposes up to 15 tokens and the full model checks them together. Passages copied from the prompt go up to 64 tokens at a time.
- **It keeps what it has read.** Follow-up questions reuse the chat so far, and saved chats survive a restart. Reopening a 16,000-token chat took 26 s instead of 416 s.
- **It loads only the experts it needs.** Mixture-of-experts models keep their busiest parts on the GPU and the rest in memory.

More in the wiki: [Architecture](https://github.com/DevElCuy/WayraLLM/wiki/Architecture-and-Fork-Heritage) and [Serving and drafting](https://github.com/DevElCuy/WayraLLM/wiki/Serving-and-Speculative-Engines).

## Documentation

| Guide | What's in it |
| :--- | :--- |
| [Wiki](https://github.com/DevElCuy/WayraLLM/wiki) | Benchmarks per model, accuracy, architecture |
| [Muse server](https://github.com/DevElCuy/WayraLLM/blob/main/docs/muse-server.md) | Every option, saved chats, deployment, limits |
| [Colab playbooks](https://github.com/DevElCuy/WayraLLM/blob/main/docs/colab.md) | Setup, memory budgets, measured speeds |
| [Expert slots](https://github.com/DevElCuy/WayraLLM/blob/main/docs/expert-slots.md) | OLMoE and PhiMoE options, memory needs, quality tests |
| [Layer streaming](https://github.com/DevElCuy/WayraLLM/blob/main/docs/layer-streaming.md) | `AutoModel` options, macOS, notebooks, FAQ, upstream news |
| [Training](https://github.com/DevElCuy/WayraLLM/blob/main/docs/training.md) | LoRA training on a small GPU |

## AirLLM heritage

WayraLLM is based on [AirLLM](https://github.com/lyogavin/airllm), created by Gavin Li, and keeps its layer streaming and training code. We thank him and the upstream contributors. AirLLM in turn builds on [SimJeg](https://github.com/SimJeg)'s work for a Kaggle competition ([code](https://www.kaggle.com/code/simjeg/platypus2-70b-with-wikipedia-rag), [discussion](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446414)). Upstream's news and measurements are kept under its name in the [layer streaming guide](https://github.com/DevElCuy/WayraLLM/blob/main/docs/layer-streaming.md).

If you use this fork in research, name [WayraLLM](https://github.com/DevElCuy/WayraLLM) and the commit you used. For the original work, cite:

```bibtex
@software{airllm2023,
  author = {Gavin Li},
  title = {AirLLM: scaling large language models on low-end commodity computers},
  url = {https://github.com/lyogavin/airllm/},
  version = {0.0},
  year = {2023},
}
```

## Contributing

Ideas, bug reports and pull requests are welcome. Measurements from other hardware help a lot; please include the model, the settings and the exact commit. If WayraLLM is useful to you, star [the repository](https://github.com/DevElCuy/WayraLLM) ([star history](https://star-history.com/#DevElCuy/WayraLLM&Timeline)) or [support its development](https://www.paypal.com/donate/?hosted_button_id=6PBDAF32TUG74).

> [!WARNING]
> **WayraLLM has no official token or cryptocurrency.**
> The maintainer does not endorse coins or tokens using the project's name and will never ask you to buy one, connect a wallet, or "claim" rewards. Please be careful with anyone claiming otherwise.
>
> To support WayraLLM's development, use the [PayPal donation link](https://www.paypal.com/donate/?hosted_button_id=6PBDAF32TUG74).
