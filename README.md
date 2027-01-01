# Muse Glimmer 1.5 30B · Trellis Metal

[Download the runner](https://github.com/RishTheFish21/muse-trellis-metal/releases/download/v0.1.0-preview.1/muse-trellis-metal-preview.zip) · [Weights on Hugging Face](https://huggingface.co/RishTheFish/Muse-Glimmer-1.5-30B-Trellis-Metal) · [Install](#install) · [Measurements](RESULTS.md) · [ModelLab](https://github.com/RishTheFish21/ModelLab)

Run Muse Glimmer’s 30B text model locally on an Apple M5. Trellis Metal reduces the original 55.71 GB of BF16 text weights to 6.60 GB. The runner peaked at 7.02 GiB on a 24 GB M5 MacBook Air.

[![Original Muse BF16 55.71 GB, Trellis Metal 6.60 GB. Short paired tests on a 24 GB MacBook Air M5 reached 2.72 tokens/s for Trellis and 2.37 for Ora in the same decoder. The standalone process peaked at 7.02 GiB.](trellis-results.png)](RESULTS.md)

On four short prompts Trellis decoded 15.1% faster than [Ora’s 1.9 bpw checkpoint](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR) in the same Metal runtime. It used 342 MiB more peak process memory in that comparison. The two checkpoints scored within one answer on 320 CommonsenseQA questions. WikiText perplexity was 1.55% higher with Trellis. [Full comparison and limitations](RESULTS.md)

This research preview includes a Terminal runner, tokenizer, 55 Metal programs and an offline verifier. The model uses a custom layout. For a native Mac app, a standard GGUF or a local API, use [Muse Mixed](https://github.com/RishTheFish21/muse-mac).

## Install

Start with the small compatibility check. It compiles the Metal programs and tests the tokenizer without downloading the weights. The decoder uses Metal tensor operations available on M5. Other chips and macOS versions may fail this check.

Use a native Apple silicon terminal, [Homebrew](https://brew.sh/) and Apple’s Command Line Tools. If `xcode-select -p` fails, run `xcode-select --install` first.

```sh
brew install python@3.12 llama.cpp ggml
git clone https://github.com/RishTheFish21/muse-trellis-metal.git
cd muse-trellis-metal
./muse setup
```

If you use the ZIP, open Terminal in the extracted folder and skip the Git commands. Run `chmod +x muse contribute` if the archive tool removed executable permissions. Setup installs dependencies into the folder’s own `.venv`. The first compilation can take a minute.

After the check passes, download the 54 weight files once. The default location is `~/Models/Muse-Trellis`. The launcher verifies each file against the [pinned model manifest](trellis.json). If interrupted, repeat the download command to reuse completed files.

```sh
./muse download
./muse demo
./muse chat
```

The demo asks what seven times eight is. In chat, enter one question per line and type `/quit` to unload. The runner reuses identical input blocks across questions. Each question starts a fresh conversation.

### Use an external SSD or a previous download

Choose one of these commands. Replace the example path with your own.

```sh
# Download directly to a mounted drive.
./muse download "/Volumes/My SSD/Muse-Trellis"

# Or select a folder you already downloaded from Hugging Face.
./muse use "/Volumes/My SSD/muse-metal"
```

Both commands leave the model on the selected drive and link its `weights` folder to this checkout. They run the code from this repository. Keep the drive connected until the process exits. Use `./muse verify` for a full offline check of the weights, kernels and tokenizer.

### Use in a script

```sh
printf '%s\n' 'Why do tides change? Answer in one sentence.' | ./muse run --stats
./muse run --prompt "Explain a binary search." --context 2048 --max-tokens 512 --stream
```

Answers go to standard output. Diagnostics and optional timings go to standard error. Generation is greedy with low reasoning effort. The default 1,024 context slots include the message template and up to 256 new tokens. Reasoning tokens count toward this limit. If a reply ends early, try a larger token budget and context. See `./muse run --help` for options.

## Memory and compatibility

- The toolchain check requires 3 GiB of free plus file-backed memory. Model loading requires at least 8 GiB available. Installed RAM includes memory used by macOS and other apps.
- Keep more than 11 GiB free on the macOS temporary volume. This disk-space check also applies when weights live on an external drive.
- The runner stops on elevated memory pressure, 128 MiB of new system swap, serious heat or ten continuous minutes on battery. A session has a 30-minute time limit. Save important work first.
- We tested one 24 GB M5 MacBook Air. Reports from 16 GB and 24 GB Macs are especially helpful. All M-series Macs and RAM sizes are welcome, including machines that fail the compatibility check. [Run a local test](CONTRIBUTING.md) · [Share a reviewed report](https://github.com/RishTheFish21/muse-trellis-metal/issues/new?template=mac-benchmark.md)

## How it works

Each of the 52 layers has three feed-forward projections. We evaluated all eight ways of choosing between Ora’s representation and a new grouped trellis fit from [Meta’s BF16 weights](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) for those three projections. A size-constrained search selected 70 new fits and kept 86 from Ora. Small index maps let each projection use its own channel order. The checkpoint stores only the selected version of each matrix.

The [Metal decoder](decoder.mm) runs all 52 layers. The [loader](engine.py) verifies the packed weights and reads embedding rows on demand. llama.cpp provides the tokenizer and GGML decodes the embedding rows. The text weights stay on Hugging Face. The runner works offline after setup and download.

[Architecture and verification](BUILD.md) · [Measurement data](measurements.json) · [Contributing](CONTRIBUTING.md)

## Credits and license

This independent project builds on Meta’s Muse Glimmer, [Ora Computing](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR), [QTIP](https://arxiv.org/abs/2406.11235), [ExLlamaV3](https://github.com/turboderp-org/exllamav3) and tokenizer metadata from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF). The original runner code uses [Apache 2.0](LICENSE). See [NOTICE](NOTICE), [Ora’s original notice](NOTICE-Ora) and [Meta’s usage policy](USAGE_POLICY.md) for revisions, changes and terms.
