"""Prepare and verify the original CPU encoder files at the R8 model revision."""
import argparse
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
MODEL_REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'

# LFS SHA-256 for the tensor file, Git blob IDs for the published plain files.
FILES = {
    'model.safetensors': '53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db',
    'modules.json': '952a9b81c0bfd99800fabf352f69c7ccd46c5e43',
    '1_Pooling/config.json': 'd1514c3162bbe87b343f565fadc62e6c06f04f03',
    'config.json': '72b987fd805cfa2b58c4c8c952b274a11bfd5a00',
    'config_sentence_transformers.json': 'fd1b291129c607e5d49799f87cb219b27f98acdf',
    'sentence_bert_config.json': '59d594003bf59880a884c574bf88ef7555bb0202',
    'special_tokens_map.json': 'e7b0375001f109a6b8873d756ad4f7bbb15fbaa5',
    'tokenizer.json': 'cb202bfe2e3c98645018a6d12f182a434c9d3e02',
    'tokenizer_config.json': 'c79f2b6a0cea6f4b564fed1938984bace9d30ff0',
    'vocab.txt': 'fb140275c155a9c7c5a3b3e0e77a9e839594a938',
}


def verify(folder):
    for name, expected in FILES.items():
        path = folder / name
        if len(expected) == 64:
            digest = hashlib.sha256()
        else:
            digest = hashlib.sha1(f'blob {path.stat().st_size}\0'.encode(), usedforsecurity=False)
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b''):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f'MiniLM file does not match the pinned revision: {name}')


def prepare(destination):
    if destination.exists():
        verify(destination)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / 'snapshot'
        for name in FILES:
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f'https://huggingface.co/{MODEL_NAME}/resolve/{MODEL_REVISION}/{name}'
            subprocess.run(['curl', '--fail', '--silent', '--show-error', '--location', '--proto', '=https',
                            '--proto-redir', '=https', '--retry', '3', '--connect-timeout', '10', '--max-time', '300',
                            '--output', str(path), url], check=True)
        verify(stage)
        try:
            stage.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            verify(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    prepare(parser.parse_args().destination)
