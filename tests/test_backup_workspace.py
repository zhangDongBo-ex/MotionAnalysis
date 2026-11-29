import hashlib
import json
import zipfile
import sqlite3
from contextlib import closing

import pytest

from scripts.backup_workspace import verify_archive, backup_database


def archive(tmp_path, *, payload=b'snapshot', expected=b'snapshot', name='workspace/src/app.ts', extra=False):
    path = tmp_path / 'backup.zip'
    with zipfile.ZipFile(path, 'w') as target:
        target.writestr(name, payload)
        target.writestr('backup-manifest.json', json.dumps({
            'schema': 'motion-workspace-backup-v1', 'files': {
                name: {'size': len(expected), 'sha256': hashlib.sha256(expected).hexdigest()},
            },
        }))
        if extra:
            target.writestr('unlisted.txt', 'unexpected')
    return path


def test_backup_verification_hashes_every_member_and_the_archive(tmp_path):
    path = archive(tmp_path)
    result = verify_archive(path)
    assert result['files_verified'] == 1
    assert result['uncompressed_bytes'] == len(b'snapshot')
    assert result['archive_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_changed_payload_fails_verification(tmp_path):
    with pytest.raises(ValueError, match='Checksum mismatch'):
        verify_archive(archive(tmp_path, payload=b'changed'))


def test_unlisted_file_fails_verification(tmp_path):
    with pytest.raises(ValueError, match='file lists differ'):
        verify_archive(archive(tmp_path, extra=True))


@pytest.mark.parametrize('name', ['../escape.txt', '/absolute.txt', 'C:/drive.txt', 'workspace\\escape.txt'])
def test_unsafe_restore_paths_are_rejected(tmp_path, name):
    with pytest.raises(ValueError, match='Unsafe archive path'):
        verify_archive(archive(tmp_path, name=name))


def test_database_snapshot_preserves_data_and_releases_windows_handles(tmp_path):
    source = tmp_path / 'source.sqlite3'
    target = tmp_path / 'snapshot.sqlite3'
    with closing(sqlite3.connect(source)) as db:
        db.execute('CREATE TABLE review (name TEXT)')
        db.execute("INSERT INTO review VALUES ('Test reviewer')")
        db.commit()
    backup_database(source, target)
    with closing(sqlite3.connect(target)) as db:
        assert db.execute('SELECT name FROM review').fetchone() == ('Test reviewer',)
    target.unlink()
    assert source.exists() and not target.exists()
