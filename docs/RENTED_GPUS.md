# Running experiments on a rented GPU or TPU (Google Colab)

How to use Colab from the terminal for langres experiments, what each machine costs and which
one to pick. Written on 2026-12-24. Prices change: `colab usage` shows the current rate while a
machine is on.

## Connect

```bash
brew install google-colab-cli
colab usage        # signs in on the first call, then shows the balance and the rate
colab sessions     # machines that are on, and therefore cost units
colab stop -s NAME # switch one off
```

Units come with a Google AI Pro or Colab subscription; extra units cost about $10 per 100. We
could only have **one machine at a time**, and a second request waits or is refused. A machine is
not guaranteed: a request can wait for a free one.

## Run a script

`examples/research/size_quantization/colab_job.sh` rents a machine, runs one Python file,
fetches the log and always switches the machine off, also after an error or the time limit:

```bash
examples/research/size_quantization/colab_job.sh L4 45 job.py job.log
```

- The script has to print `ALL DONE` at the end. Without it the job runs to the time limit.
- The machine is empty and is deleted afterwards. Whatever is not in the log is lost, so print
  the results.
- Send public datasets only, and no keys.
- `colab exec` with a large file lost its connection. The script uploads the file and runs it in
  the background instead.
- Closing the laptop stops the script but not the machine. Run `colab sessions` afterwards.

## What a unit buys

| Machine | Memory | Units per hour | Memory bandwidth | Bandwidth per unit |
|---|---|---|---|---|
| T4 | 16 GB | **1.32** | 320 GB/s | 242 |
| L4 | 24 GB | **2.73** | 300 GB/s | 110 |
| A100 | 40 GB | 5.3–7 | 1,555 GB/s | 222–293 |
| A100 | 80 GB | 6.8–8.9 | 2,039 GB/s | 229–300 |
| G4 | 96 GB | 8.7–10 | 1,597 GB/s | 160–184 |
| TPU v5e-1 | 16 GB | 2.9 | 819 GB/s | 282 |
| TPU v6e-1 | 32 GB | 4.1–5 | 1,638 GB/s | 328–400 |

**Bold** prices were measured on our account. The others are
[reported by a third party](https://fastero.com/blog/colab-compute-units) and not checked.
Bandwidth is the vendors' figure in GB/s, and the last column is GB/s for one unit per hour. An
H100 was refused for our account, and on 2026-12-24 no G4 was free.

Bandwidth is a first guess for how fast a model answers. Only a run of the real job decides.
