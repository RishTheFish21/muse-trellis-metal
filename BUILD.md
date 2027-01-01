# Build and verification

## What this repository contains

The [pinned Hugging Face release](https://huggingface.co/RishTheFish/Muse-Glimmer-1.5-30B-Trellis-Metal/tree/1dacc1d880642090ceb51a3dd8e101e86c4745cf) supplies 54 weight files. The Git repository includes the exact runner, tokenizer metadata, configuration, 55 Metal sources, measurement file and packed-layout index from that release. GitHub adds the launcher, installer, tests and voluntary report tool. You can use the model without the original 55.71 GB checkpoint.

The public code covers inference and verification. The original optimization search, calibration examples and model-fitting pipeline remain outside this package. The manifest describes the selected routes but cannot recreate the fitted weights by itself.

## From disk to Metal

1. [weights.py](weights.py) requests only missing weight files from the fixed revision, verifies existing files offline and links the chosen storage folder. It never downloads runtime code. [runner.py](runner.py) pins the SHA-256 of [trellis.json](trellis.json).
2. [layout.py](layout.py) checks the manifest, per-kernel hashes and tensor headers. Every layer records three decisions in gate, up and down order. `O` keeps Ora’s projection. `T` uses a new grouped trellis fit. The 52 layers contain 19 fitted gates, 26 fitted up projections and 25 fitted down projections. The other 86 projections retain Ora’s codes.
3. [vocabulary.py](vocabulary.py) verifies the vocabulary-only metadata and builds [muse_vocab.cpp](muse_vocab.cpp) in a temporary directory. The launcher links the Homebrew llama.cpp and GGML libraries under `/opt/homebrew`.
4. [engine.py](engine.py) compiles [decoder.mm](decoder.mm) with Clang and loads the selected [Metal programs](kernels). It hashes each shard while loading it. Embedding lookups read selected rows. The inference path never loads a second copy of every candidate projection.
5. [runner.py](runner.py) processes prefill in blocks of 16 and decodes greedily. It reuses matching complete prefix blocks within one interactive process. The final block is computed again for logits. `/quit` releases the process.

The default profile uses 1,024 total slots with up to 256 generated tokens. For the compatibility and memory limits see [Install](README.md#install). The monitor samples system memory pressure, swap, power and thermal state. It cannot read an external drive’s temperature.

## Verify a download

```sh
shasum -a 256 -c SHA256SUMS
./muse doctor
./muse verify
```

The first command checks the source package. The second needs a prepared Python environment and no weights. The last reads 6,602,455,696 weight bytes and validates their hashes and layout without loading the model into Metal.

To use the runner directly after setup, call `.venv/bin/python -IB runner.py --demo --stats`. To inspect raw measurements without running the model, see [measurements.json](measurements.json) and [the study notes](RESULTS.md).

## Rebuild the runner ZIP

From a clean Git checkout on macOS with Python 3.12, run the following commands.

```sh
python3.12 -IBS -m unittest discover -s tests
python3.12 -IBS tools/package.py --out ../muse-trellis-metal-preview.zip
```

The archive contains source, tokenizer metadata and kernel files. The packager checks its file list against Git and hashes each file. The ZIP uses fixed paths, permissions and timestamps. The printed digest can be compared with the release checksum. The separate model files, Python environment, temporary libraries and reports stay outside the archive.

To regenerate the chart from the checked-in measurements on macOS, run `swift tools/draw.swift`. For a new release, review and stage the intended changes, regenerate `SHA256SUMS` with `python3.12 -IBS tools/package.py --update-checksums`, then stage the updated checksum file and verify the package again.
