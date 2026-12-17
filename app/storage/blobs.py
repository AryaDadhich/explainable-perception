"""Blob storage behind a tiny interface.

LocalBlobStore writes to a directory (on Hugging Face Spaces: /data if
persistent storage is enabled, otherwise the container's ephemeral disk).
Swapping in S3 means implementing the same three methods with boto3.
"""
from __future__ import annotations

import os
import re

_SAFE = re.compile(r"^[a-z0-9_]+/[A-Za-z0-9_.-]+$")


class LocalBlobStore:
    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def _path(self, key: str) -> str:
        if not _SAFE.match(key) or ".." in key:      # blocks path traversal
            raise ValueError("bad blob key")
        return os.path.join(self.root, key)

    def put(self, key: str, data: bytes) -> str:
        p = self._path(key)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, p)
        return key

    def path(self, key: str) -> str:
        return self._path(key)

    def exists(self, key: str) -> bool:
        try:
            return os.path.exists(self._path(key))
        except ValueError:
            return False
