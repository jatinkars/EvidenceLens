"""Optional ColPali adapter. Import weights only in real-model mode."""

import hashlib
from pathlib import Path


MODEL = "vidore/colpali-v1.3"
BACKBONE = "vidore/colpaligemma-3b-pt-448-base"
BACKBONE_REVISION = "30ab955d073de4a91dc5a288e8c97226647e3e5a"


def linear_fp32_on_cpu():
    """Low-memory CPU kernel: BF16 weights and activations, FP32 accumulation inside linear layers.

    Halves resident memory against FP32 weights (the 3B backbone no longer needs ~12 GB) and avoids the
    slow native BF16 CPU path. Not guaranteed bitwise equal to the default kernel, so the choice is
    written into the index and must match at search time.
    """
    import torch
    from torch.nn import functional

    if getattr(functional.linear, "_evidencelens", False):
        return
    native = functional.linear

    def linear(input, weight, bias=None):
        if input.device.type == "cpu" and input.dtype == weight.dtype == torch.bfloat16:
            bias = None if bias is None else bias.float()
            return native(input.float(), weight.float(), bias).to(torch.bfloat16)
        return native(input, weight, bias)

    linear._evidencelens = True
    functional.linear = linear


class Encoder:
    def __init__(self, *, revision, device, precision="auto", base_revision=BACKBONE_REVISION, cpu_kernel="native"):
        from importlib.metadata import version

        import torch
        from colpali_engine.models import ColPali, ColPaliProcessor
        from huggingface_hub import snapshot_download

        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torch, self.device = torch, device
        if cpu_kernel not in ("native", "bf16-fp32-linear"):
            raise ValueError("Unknown CPU kernel")
        if cpu_kernel != "native":
            if device != "cpu" or precision not in ("auto", "bf16"):
                raise ValueError("The low-memory kernel is for CPU with BF16 weights")
            precision = "bf16"
            linear_fp32_on_cpu()
        if precision == "auto":
            if device.startswith("cuda"):
                with torch.cuda.device(device):
                    precision = "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"
            else:
                precision = "fp32"
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
        adapter = snapshot_download(MODEL, revision=revision, allow_patterns=["*.json", "adapter_model.safetensors"],
                                    ignore_patterns=["*/*"])
        # This pinned Transformers version uses the saved slow image processor
        # and the available fast tokenizer (no SentencePiece model file needed).
        self.processor = ColPaliProcessor.from_pretrained(adapter)
        # Local adapter resolution and the explicit base revision deliberately differ.
        self.model, report = ColPali.from_pretrained(
            adapter, revision=base_revision, torch_dtype=dtype, use_safetensors=True,
            low_cpu_mem_usage=True, output_loading_info=True,
        )
        expected_unused = {"model.lm_head.weight", "model.language_model.lm_head.weight"}
        if (report["missing_keys"] or report["mismatched_keys"] or report["error_msgs"]
                or set(report["unexpected_keys"]) - expected_unused or not self.model.active_adapters()):
            raise RuntimeError(f"Unexpected ColPali checkpoint loading result: {report}")
        self.model.to(device).eval()
        self.model.requires_grad_(False)
        self.spec = {"model": MODEL, "revision": revision, "base_model": BACKBONE, "base_revision": base_revision,
                     "dtype": str(dtype), "precision": precision, "mask": "attention",
                     "query_prefix": self.processor.query_prefix,
                     "runtime": {p: version(p) for p in ("colpali-engine", "torch", "transformers", "peft")}}
        if cpu_kernel != "native":
            self.spec["cpu_linear_kernel"] = cpu_kernel

    def _embed_one(self, encoded):
        encoded = encoded.to(self.device)
        with self.torch.inference_mode():
            output = self.model(**encoded, use_cache=False)
        return output[0, encoded["attention_mask"][0].bool()].float().cpu().numpy()

    def query(self, query):
        if not query.strip():
            raise ValueError("Enter a nonempty query")
        return self._embed_one(self.processor.process_queries([query]))

    def image(self, image):
        return self._embed_one(self.processor.process_images([image.convert("RGB")]))

    def pdf_pages(self, inputs):
        import pypdfium2 as pdf

        for path in map(Path, inputs):
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else None
                if digest is None:
                    h = hashlib.sha256()
                    for part in iter(lambda: handle.read(1024 * 1024), b""):
                        h.update(part)
                    digest = h.hexdigest()
            with pdf.PdfDocument(path) as document:
                for i in range(len(document)):
                    page = document[i]
                    try:
                        # Freeze rendering policy, avoid unbounded bitmaps on giant pages.
                        scale = min(2.0, 2048 / max(page.get_size()))
                        bitmap = page.render(scale=scale)
                        try:
                            encoded = self.image(bitmap.to_pil())
                        finally:
                            bitmap.close()
                    finally:
                        page.close()
                    yield {"page_id": f"{digest}:{i+1}", "source": path.name, "page": i+1}, encoded
