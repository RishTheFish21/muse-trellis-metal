# Test Trellis Metal on your Mac

Results from 16 GB and 24 GB Macs are especially useful. We welcome every M-series chip and RAM size, including setups where Metal compilation stops. You can contribute without downloading weights or sharing a conversation.

## Test without weights

Follow [Install](README.md#install) through `./muse setup`. Once the Python environment exists, you can save the result of the compatibility check even if a Metal program fails to compile.

```sh
./contribute --check-only --preview
./contribute --check-only --out compatibility.report.json
cat compatibility.report.json
```

This compiles the 55 Metal programs, checks the tokenizer and tests the local toolchain. It does not load the model. If it fails, skip the weight download. If setup stopped before installing Python dependencies, report that failure by hand.

## Test one answer

Close any running Muse session. Connect power, leave your other apps in a stable state and complete the [weight download](README.md#install) or select an existing copy. Then run the commands below. Use new filenames each time.

```sh
./contribute --preview
./contribute --out arithmetic.report.json
cat arithmetic.report.json
```

This starts a fresh process, loads the model, asks a fixed multiplication question and checks for the answer `56` within 128 generated tokens and 1,024 context slots. It is a compatibility test. Its timings use a different workload from the [published four-prompt experiment](RESULTS.md). A stop returns a nonzero exit status and, when possible, a report with a short reason. A stop is useful data.

## What to share

Both modes are local and voluntary. Nothing uploads automatically. Review the file first. [Open a Mac test issue](https://github.com/RishTheFish21/muse-trellis-metal/issues/new?template=mac-benchmark.md) and paste only what you want to make public. Mention internal storage or external SSD, first load or reload, and whether other apps were busy.

The [report generator](report.py) records the model manifest hash, chip family, macOS version, memory, initial system swap and power, run outcome, elapsed time and, when available, fixed-test token counts, timings and resource peaks. Missing values are null. The report excludes prompts, answers, raw errors, paths, hostnames, account names, hardware identifiers and credentials. A rare hardware configuration could still identify you. Avoid posting unredacted Terminal screenshots.

## Common stops

| Outcome | What to check |
| --- | --- |
| `headroom` | Allow at least 3 GiB available for the compatibility check and 8 GiB for inference. |
| `pressure`, `swap` or `memory_limit` | Close large apps and try later. The process cap is 7.5 GiB. The swap guard uses system-wide growth. |
| `thermal` or `power` | Let the Mac cool down or reconnect power. |
| `temporary_space` | Keep more than 11 GiB free on the temporary volume. |
| `missing_file` or `integrity` | Reconnect the drive and run `./muse verify`. Move a damaged shard aside and rerun `./muse download` with the same directory. |
| `metal`, `dependencies` or `other_stop` | Run `./muse doctor` interactively and share a redacted error if useful. |
| `time_limit` | The contribution test stops after ten minutes. |

## Contribute code

Run `python3.12 -IBS -m unittest discover -s tests` before submitting. These tests use local fixtures and require no downloads or GPU. For changes to the decoder, also run `./muse doctor` and describe the hardware, prompt length, generation length, memory and speed you measured. Keep weights, reports and personal paths out of Git. See [Build and verification](BUILD.md) for packaging checks.
