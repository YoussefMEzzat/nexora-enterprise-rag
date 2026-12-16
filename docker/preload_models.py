"""Download the embedder and the reranker into HF_HOME at build time (PRELOAD_MODELS=1).

For hosts without a persistent volume (e.g. a free Hugging Face Space): otherwise every restart
downloads ~3 GB of models before the first answer.
"""
import os

from huggingface_hub import snapshot_download

for repo in (os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base"),
             os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")):
    # safetensors only: skips duplicate PyTorch/ONNX/OpenVINO weights the libraries don't load
    snapshot_download(repo, allow_patterns=["README.md", "*.json", "*.safetensors", "*.txt", "*.model", "sentencepiece*",
                                            "1_Pooling/*", "modules.json"])
    print(f"cached {repo}")
