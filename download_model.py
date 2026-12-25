"""Download only the official pinned, quantized ONNX weights and tokenizer."""
from pathlib import Path
import hashlib
import urllib.request
from assistant import MODEL_ID, MODEL_REV, MODEL_DIR, MODEL_FILES, MODEL_SHA256

# Files from the upstream model repository are data, not executable Python.
def download(directory=MODEL_DIR):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    for name,remote in MODEL_FILES.items():
        target=directory/name
        if not target.exists():
            temp=target.with_suffix(target.suffix+".part")
            url=f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REV}/{remote}"
            print("Downloading",remote)
            with urllib.request.urlopen(url,timeout=90) as response, temp.open("wb") as out:
                while chunk:=response.read(1024*1024): out.write(chunk)
            temp.replace(target)
        digest=hashlib.sha256(target.read_bytes()).hexdigest()
        if digest!=MODEL_SHA256[name]:raise ValueError(f"Integrity check failed: {name}; remove it and download again.")
        print(name, digest)
    return directory
if __name__=="__main__":download()
