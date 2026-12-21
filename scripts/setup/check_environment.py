"""Inspect installed package metadata without importing CUDA libraries."""
import importlib.metadata as md
import json
import platform

NAMES=("torch","torchvision","transformers","accelerate","peft","safetensors","tensorflow",
       "mujoco","robosuite","bddl","timm","numpy","dlimp","libero","vla-adapter")
def main():
    versions={}
    for name in NAMES:
        try:versions[name]=md.version(name)
        except md.PackageNotFoundError:versions[name]=None
    print(json.dumps(dict(python=platform.python_version(),platform=platform.platform(),packages=versions),indent=2))
if __name__=="__main__":main()
