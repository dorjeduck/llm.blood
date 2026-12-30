# llm.blood

This project is a port of Andrej Karpathy's [llm.c](https://github.com/karpathy/llm.c) to [Blood](https://blood-lang.org), by way of its Mojo port [llm.mojo](https://github.com/dorjeduck/llm.mojo). Visit [llm.c](https://github.com/karpathy/llm.c) for a detailed explanation of the original project. The port itself was done by Claude, Anthropic's AI assistant.

**Notes:**

- llm.blood requires **Blood 0.0.28** (pinned in `package.blood`). Blood is in early pre-alpha and changes quickly.
- llm.blood is a port of the current version of llm.c ([train_gpt2.c @ 16c990f](https://github.com/karpathy/llm.c/blob/16c990f/train_gpt2.c)), CPU only. Like llm.c, the training program is a single file: `train_gpt2.blood`.
- It splits the work across threads like llm.mojo, except where Blood requires otherwise:
  - tensors are separate arrays, read through bounds-checked slices: Blood refuses raw pointers in parallel loops
  - a parallel loop writes a single array, so layers that write several (layernorm forward, attention, AdamW, ...) use one loop per array
  - `exp`, `tanh` and `cosh` run one value at a time: Blood has no SIMD versions of them

## Prerequisite

Before using llm.blood for the first time, run the following preparatory commands in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python dev/data/tinyshakespeare.py
python train_gpt2.py
```

The Python scripts are from llm.c. `dev/data/tinyshakespeare.py` downloads and tokenizes the tinyshakespeare dataset (`dev/data/tinystories.py` does the same for the larger TinyStories). `train_gpt2.py` downloads the GPT-2 weights and writes `gpt2_124M.bin`, `gpt2_tokenizer.bin` and `gpt2_124M_debug_state.bin`.

## How to use

### Step 1: Install Blood

```bash
curl -fsSL https://blood-lang.org/install.sh | sh -s -- --version 0.0.28
```

### Step 2: Build and run the training program

```bash
BLOOD_CPU=native blood build llm.train_gpt2.main -o train_gpt2
./train_gpt2
```

> **Note**: On macOS, if Homebrew's clang comes first in your `PATH`, linking fails with `ld: library not found for -lSystem`. Use Apple's clang instead: `BLOOD_CC=/usr/bin/clang BLOOD_CPU=native blood build ...`

## Test

`test_gpt2.blood` is a port of llm.c's `test_gpt2.c`. It checks the logits, the loss and 10 training steps against the PyTorch reference in `gpt2_124M_debug_state.bin`:

```bash
BLOOD_CPU=native blood build llm.test_gpt2.main -o test_gpt2
./test_gpt2
```

In our runs, the logits, the loss and all 10 training losses match PyTorch. The parameter gradients do not, but llm.c's own `test_gpt2.c` fails the same way on the same reference file, so the mismatch points to that file rather than to the port.

## Benchmarks

Average training loop time on an Apple M2 Pro (10 cores): B=4, T=64, 41 steps, fp32, the first step dropped as warmup. The OpenMP-enabled train_gpt2.c runs with 10 threads.

| Implementation             | Average Training Loop Time | Throughput |
|----------------------------|----------------------------|------------|
| train_gpt2.mojo            | 1255 ms                    | 204 tok/s  |
| train_gpt2.blood           | 1543 ms                    | 165 tok/s  |
| train_gpt2.c (with OpenMP) | 1684 ms                    | 152 tok/s  |
| train_gpt2.c (no OpenMP)   | 6372 ms                    | 40 tok/s   |

The Mojo and C numbers are from [llm.mojo](https://github.com/dorjeduck/llm.mojo)'s benchmark, the Blood number from a single run on the same machine. They are meant as a general comparison rather than precise, repeatable metrics.

!['Average Throughput'](imgs/throughput_chart.png)

## License

MIT
