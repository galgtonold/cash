"""A code file is digested once per settled version, not once per stored
analysis that read it.

Each cached function's stored analysis checks every file it read against
the digest of its text when it is loaded, and the functions of one
process share most of those files: nilearn's maskers loaded the same
modules again for each function. The digest is kept per file version
(mtime, size, change time, inode) once the file has settled, as module
texts already are, and stays a digest of the text: a save moves the
version, even one that puts the mtime back and keeps the size.
"""

from __future__ import annotations

import hashlib
import os

import pytest

from cash import source_reading


@pytest.fixture
def reads(monkeypatch):
    count = []
    real = source_reading.read_code_file

    def counting(path):
        count.append(path)
        return real(path)

    monkeypatch.setattr(source_reading, "read_code_file", counting)
    return count


def blake(data: bytes) -> str:
    return hashlib.blake2b(data, digest_size=20).hexdigest()


@pytest.mark.skipif(os.name == "nt", reason="the change time does not move with every write on Windows")
def test_a_settled_file_is_read_once_and_a_save_is_still_seen(tmp_path, monkeypatch, reads):
    monkeypatch.setattr(source_reading, "SETTLED_SECONDS", -1.0)  # settled at once
    path = tmp_path / "helpers.py"
    path.write_bytes(b"x = 1\n")
    first = source_reading.code_file_digest(str(path))
    assert source_reading.code_file_digest(str(path)) == first == blake(b"x = 1\n")
    assert len(reads) == 1, "a settled file was read again at the same version"

    st = os.stat(path)
    path.write_bytes(b"x = 2\n")  # same size,
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))  # mtime put back
    assert source_reading.code_file_digest(str(path)) == blake(b"x = 2\n")
    assert len(reads) == 2


def test_a_file_that_has_not_settled_is_read_every_time(tmp_path, monkeypatch, reads):
    monkeypatch.setattr(source_reading, "SETTLED_SECONDS", 3600.0)
    path = tmp_path / "helpers.py"
    path.write_bytes(b"x = 1\n")
    assert source_reading.code_file_digest(str(path)) == source_reading.code_file_digest(str(path))
    assert len(reads) == 2
