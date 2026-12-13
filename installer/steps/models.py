"""Download models from Hugging Face, optionally prune removed ones."""

import os
from pathlib import Path
import shlex
import shutil

from ..step import Step

HF_BIN = "/srv/llm/venv/bin/hf"
HF_HOME = "/srv/llm/cache/huggingface"
MODELS_DIR = Path("/srv/llm/models")


class ModelsStep(Step):
    name = "models"
    description = "Download models from Hugging Face"

    def check(self) -> bool:
        # Always run — we need to diff desired vs installed.
        return False

    def run(self) -> None:
        desired_dirs = {m.dir or m.id for m in self.config.models}
        installed_dirs = {
            p.name for p in MODELS_DIR.iterdir() if p.is_dir()
        } if MODELS_DIR.exists() else set()

        to_download = [m for m in self.config.models if not is_downloaded(m)]
        to_link = [m for m in self.config.models if m.links]

        to_remove = installed_dirs - desired_dirs

        if not to_download and not to_remove and all(links_ok(m) for m in to_link):
            print("   All models up to date")
            return

        # Download new/missing models
        for model in to_download:
            print(f"   Downloading {model.id} from {model.repo} ...")
            model_dir = Path(model.local_dir)
            model_dir.mkdir(parents=True, exist_ok=True)
            self.sh(f"chown llm:llm {model_dir}")

            if model.files:
                cmd = (
                    f"sudo -u llm env HF_HOME={HF_HOME} {HF_BIN} download "
                    f"{model.repo} {' '.join(shlex.quote(f) for f in model.files)} "
                    f"--local-dir {model.local_dir}"
                )
            elif model.include:
                cmd = (
                    f"sudo -u llm env HF_HOME={HF_HOME} {HF_BIN} download "
                    f"{model.repo} "
                    f"--include '{model.include}' "
                    f"--local-dir {model.local_dir}"
                )
            else:
                raise ValueError(f"Model {model.id}: must specify 'file' or 'include'")

            self.sh_live(cmd)

        # Links after every download, since a target can be another model's file
        for model in to_link:
            for name in make_links(model):
                print(f"   Linked {model.id}: {name} -> {model.links[name]}")
                self.sh(f"chown -h llm:llm {shlex.quote(str(Path(model.local_dir) / name))}")

        # Prune removed models
        if to_remove:
            if self.config.prune:
                for model_id in sorted(to_remove):
                    path = MODELS_DIR / model_id
                    print(f"   Pruning {model_id} ({path}) ...")
                    shutil.rmtree(path)
            else:
                print(f"   Orphaned models (pass --prune to remove): {', '.join(sorted(to_remove))}")


def is_downloaded(model) -> bool:
    """True if a model's files are on disk (for include models, any GGUF)."""
    model_dir = Path(model.local_dir)
    if model.files:
        return all((model_dir / f).is_file() for f in model.files)
    return model_dir.exists() and any(model_dir.rglob("*.gguf"))


def links_ok(model) -> bool:
    """True if every link exists, points where models.toml says and resolves."""
    for name, target in model.links.items():
        path = Path(model.local_dir) / name
        if not path.is_symlink() or os.readlink(path) != target or not path.exists():
            return False
    return True


def make_links(model) -> list[str]:
    """Create or fix the model's links; return the names that changed.

    Raises if a link's target is missing, or if a real file is in the way.
    """
    changed = []
    for name, target in model.links.items():
        path = Path(model.local_dir) / name
        if path.is_symlink():
            if os.readlink(path) != target:
                path.unlink()
        elif path.exists():
            raise RuntimeError(f"{model.id}: {path} exists and is not a link; not replacing it")
        if not path.is_symlink():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(target)
            changed.append(name)
        if not path.exists():
            raise RuntimeError(f"{model.id}: link {path} -> {target} points at nothing")
    return changed
