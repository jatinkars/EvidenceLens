"""Build a self-contained EvidenceLens GPU notebook from a tested source ZIP."""

import argparse
import base64
import hashlib
import textwrap
from pathlib import Path

import nbformat as nbf


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    archive = args.archive.read_bytes()
    digest = hashlib.sha256(archive).hexdigest()
    source_lines = "\n".join(repr(line) for line in textwrap.wrap(base64.b64encode(archive).decode(), 100))
    setup = f'''
import base64, hashlib, os, shutil, subprocess, sys
from pathlib import Path
from zipfile import ZipFile

def run(args, **kwargs):
    with subprocess.Popen([str(a) for a in args], stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, **kwargs) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, args)

if not shutil.which("nvidia-smi"):
    raise RuntimeError("No NVIDIA GPU. Select a GPU runtime under Runtime > Change runtime type.")
run(["nvidia-smi", "-L"])

source_b64 = (
{textwrap.indent(source_lines, "    ")}
)
source_bytes = base64.b64decode(source_b64)
assert hashlib.sha256(source_bytes).hexdigest() == {digest!r}
root = Path("/content/evidencelens")
root.mkdir(exist_ok=True)
archive = root / "source.zip"
archive.write_bytes(source_bytes)
with ZipFile(archive) as bundle:
    bundle.extractall(root)
source = root / "evidencelens-starter"
if not shutil.which("uv"):
    run([sys.executable, "-m", "pip", "install", "uv"])
venv = root / "venv"
python = venv / "bin" / "python"
if not python.exists():
    run(["uv", "venv", "--python", "3.12", venv])
run(["uv", "pip", "install", "--python", python, "--index",
     "pytorch=https://download.pytorch.org/whl/cu126", "torch==2.7.1+cu126",
     "torchvision==0.22.1+cu126", str(source) + "[beir,model]"])
run([python, "-c", "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"])
'''.strip()
    benchmark = '''
import json
from pathlib import Path
from google.colab import files

out = root / "full-run"
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
           HF_HUB_DISABLE_XET="1", HF_HUB_DOWNLOAD_TIMEOUT="60")
run([python, "-u", "-m", "evidencelens.resumable", "--full-only", "--out", out,
     "--device", "cuda:0", "--precision", "auto"], env=env)
result = out / "full-results.json"
rows = json.loads(result.read_text())
assert set(rows) == {"docvqa", "arxivqa"}
for name, row in rows.items():
    assert row["scope"] == "full_dataset"
    assert row["candidate_count"] == 500
    assert row["query_count"] == {"docvqa": 451, "arxivqa": 500}[name]
    gpu = row["encoder"]["encoding_hardware"]["gpu_name"]
    print(f"{name} ({gpu}; {row['encoder']['dtype']})")
    for factor in ("1", "2", "4"):
        v = row["variants"][factor]
        print(f"  {factor}x: nDCG@5 {v['ndcg_at_5']:.6f}; "
              f"retention {v['relative_ndcg_at_5']:.2%}; index bytes {v['index_bytes']:,} "
              f"({v['relative_index_bytes']:.3%} of full)")
download = root / "evidencelens-vidore-full-gpu-results.json"
download.write_bytes(result.read_bytes())
files.download(str(download))
'''.strip()
    notebook = nbf.v4.new_notebook(
        metadata={"accelerator": "GPU", "colab": {"provenance": []},
                  "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        cells=[
            nbf.v4.new_markdown_cell(
                "# EvidenceLens: Full ViDoRe GPU benchmark\n"
                "Open in [Google Colab](https://colab.research.google.com/), choose a GPU under "
                "**Runtime > Change runtime type**, then run both cells. The checkpoint and both public "
                "ViDoRe BEIR releases are pinned. No private PDF, Google Drive mount or Hugging Face "
                "token is required. The notebook downloads the completed JSON to your computer.\n\n"
                "ColPali inference runs on the GPU. Ward clustering and exact FP32 MaxSim scoring run on "
                "the same host's CPU. Encoded pages and queries are checkpointed inside the runtime, so "
                "rerunning the benchmark cell in the same Colab VM does not re-encode them. A replacement "
                "VM does not retain local checkpoints.\n\n"
                "This is runnable code, not a completed GPU run. It aborts when CUDA is unavailable."
            ),
            nbf.v4.new_code_cell(setup),
            nbf.v4.new_code_cell(benchmark),
        ],
    )
    nbf.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, str(args.output), "exec")
    nbf.write(notebook, args.output)


if __name__ == "__main__":
    main()
