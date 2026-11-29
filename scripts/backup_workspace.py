"""Archive code (including uncommitted files), Git history and local experiment data."""
import argparse
import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone, timedelta
from pathlib import Path, PurePosixPath
from uuid import uuid4
from contextlib import closing

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def digest_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def git(root, *args):
    return subprocess.run(['git', '-C', str(root), *args], check=True, capture_output=True).stdout


def backup_database(database, destination_path):
    with closing(sqlite3.connect(f'{database.as_uri()}?mode=ro', uri=True)) as source:
        with closing(sqlite3.connect(destination_path)) as destination:
            source.backup(destination)
            if destination.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('Database backup failed integrity check')


def verify_archive(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError('Duplicate archive paths')
        manifest = json.loads(archive.read('backup-manifest.json'))
        if manifest.get('schema') != 'motion-workspace-backup-v1':
            raise ValueError('Unknown backup schema')
        assets = manifest['files']
        for name in set(names) | set(assets):
            parts = PurePosixPath(name)
            if parts.is_absolute() or '..' in parts.parts or '\\' in name or ':' in name:
                raise ValueError(f'Unsafe archive path: {name}')
        if set(names) != set(assets) | {'backup-manifest.json'}:
            raise ValueError('Archive and manifest file lists differ')
        for name, expected in assets.items():
            with archive.open(name) as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != expected['sha256'] or archive.getinfo(name).file_size != expected['size']:
                raise ValueError(f'Checksum mismatch: {name}')
        return {'files_verified': len(assets), 'uncompressed_bytes': sum(f['size'] for f in assets.values()),
                'archive_bytes': path.stat().st_size, 'archive_sha256': digest_file(path)}


RESTORE = '''MotionAnalysis 本机备份恢复说明

1. 校验压缩包：将 .zip 与同名 .sha256 文件放在一起，在 PowerShell 运行
   Get-FileHash -Algorithm SHA256 -LiteralPath <压缩包路径>
   结果应与 .sha256 内的值一致。解压后还可运行：
   python workspace/scripts/backup_workspace.py --verify <压缩包路径>
   每个文件都须通过 SHA-256 和长度校验。

2. 将压缩包解压到一个新的空目录。workspace/ 是保存时的代码、构建和数据快照，
   包含未提交修改；不要直接覆盖现有项目。

3. 如需恢复 Git 历史，先在新位置运行：
   git clone --branch <backup-manifest.json 中的 branch> <解压目录>/git/history.bundle MotionAnalysis-restored
   再复制 workspace/ 的全部内容到克隆目录（包含隐藏配置文件）。
   将 metadata/deleted-tracked.json 中列出的、快照时已删除的跟踪文件移出恢复目录。
   git remote set-url origin https://github.com/zhangDongBo-ex/MotionAnalysis.git
   工作区快照代表未提交状态，不要只使用 bundle 中的历史版本。
   git/working-tree.patch 和 git/index.patch 另保留 Git 差异供核查。

4. 安装 Python 3.12、Node.js 22.18+ 和 FFmpeg（ffmpeg/ffprobe 在 PATH 中），
   在 workspace/ 或恢复后的项目目录中执行：
   py -3.12 -m venv .venv
   .\\.venv\\Scripts\\python.exe -m pip install -r requirements-lock.txt
   npm.cmd ci
   npm.cmd run build
   .\\.venv\\Scripts\\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
   打开 http://127.0.0.1:8765/ ，进入实验复盘和实验汇总。
   模型、原视频、重建结果、原图、人工复核和 SQLite 快照均已包含，无需重新标注。
   重跑研究推理时另安装 requirements-research.txt 中的可选依赖。

范围：Git 跟踪文件和未忽略的新源码、dist 构建、models、data/qa，
以及存在的 sessions/media/results/uploads/previews/thumbnails 目录和 SQLite 一致性快照。
不包含 .venv、node_modules、便携运行时、依赖缓存、服务日志和 .env 私密配置。
这是本机归档，可将整个备份目录复制到另一磁盘保存。
'''


def create_backup(root=ROOT):
    from backend import experiment_preview as preview
    from backend.experiment_summary import build_summary

    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d-%H%M%S')
    output = root / 'data/backups' / f'MotionAnalysis-{stamp}-{uuid4().hex[:6]}'
    output.mkdir(parents=True, exist_ok=False)
    archive_path = output / f'{output.name}.zip'
    created_at = datetime.now(timezone.utc).isoformat()
    files = set()
    for raw in git(root, 'ls-files', '-z', '--cached', '--others', '--exclude-standard').split(b'\0'):
        if raw:
            files.add(root / raw.decode('utf-8'))
    for folder in ('dist', 'models', 'data/qa', 'data/sessions', 'data/media', 'data/results',
                   'data/uploads', 'data/previews', 'data/thumbnails'):
        directory = root / folder
        if directory.exists():
            files.update(path for path in directory.rglob('*') if path.is_file())
    files = {path for path in files if path.is_file()}
    # Never follow links into other directories or accidentally include a previous backup.
    for path in files:
        relative = path.relative_to(root)
        if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
            raise ValueError(f'Linked file cannot be archived: {relative}')
        if relative.parts[:2] == ('data', 'backups') or path.name.startswith('.env') and path.name != '.env.example':
            raise ValueError(f'Excluded file selected: {relative}')
    preview.ROOT = root
    data = preview.load_preview()
    report = build_summary(data)
    if data.get('annotations', {}).get('kind') != 'human':
        raise ValueError('Complete the human review before archiving this experiment')
    manifest = {'schema': 'motion-workspace-backup-v1', 'created_at': created_at,
                'git_head': git(root, 'rev-parse', 'HEAD').decode().strip(),
                'branch': git(root, 'branch', '--show-current').decode().strip(),
                'origin': git(root, 'remote', 'get-url', 'origin').decode().strip(),
                'reviewer': data['annotations']['reviewer'],
                'reference_revision': report['reference_revision'], 'files': {}}
    with tempfile.TemporaryDirectory(prefix='.staging-', dir=output) as temporary:
        stage = Path(temporary)
        if not stage.resolve().is_relative_to((root / 'data/backups').resolve()):
            raise ValueError('Temporary backup directory is outside the backup root')
        bundle = stage / 'history.bundle'
        git(root, 'bundle', 'create', str(bundle), '--all')
        git(root, 'bundle', 'verify', str(bundle))
        database = root / 'data/workspace.sqlite3'
        db_copy = stage / 'workspace.sqlite3'
        if database.is_file():
            backup_database(database, db_copy)
        with zipfile.ZipFile(archive_path, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            def put(name, payload=None, path=None):
                if path is not None:
                    expected = digest_file(path)
                    size = path.stat().st_size
                    archive.write(path, name)
                    if digest_file(path) != expected:
                        raise ValueError(f'File changed during backup: {path}')
                else:
                    if isinstance(payload, str):
                        payload = payload.encode('utf-8')
                    expected = hashlib.sha256(payload).hexdigest()
                    size = len(payload)
                    archive.writestr(name, payload)
                manifest['files'][name] = {'sha256': expected, 'size': size}

            for path in sorted(files):
                put('workspace/' + path.relative_to(root).as_posix(), path=path)
            put('git/history.bundle', path=bundle)
            put('git/working-tree.patch', git(root, 'diff', '--binary', 'HEAD'))
            put('git/index.patch', git(root, 'diff', '--binary', '--cached'))
            put('metadata/git-status.txt', git(root, 'status', '--short', '--untracked-files=all'))
            deleted = [p.decode('utf-8') for p in git(root, 'diff', '--name-only', '--diff-filter=D', '-z', 'HEAD').split(b'\0') if p]
            put('metadata/deleted-tracked.json', json.dumps(deleted, ensure_ascii=False, indent=2))
            put('reports/experiment-summary.json', json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
            put('RESTORE.txt', RESTORE)
            if db_copy.is_file():
                put('workspace/data/workspace.sqlite3', path=db_copy)
            # Bind the report to the exact review bytes included in the archive.
            seed_key = 'workspace/data/qa/elbow-v5-annotations/ai-reference.json'
            review_key = 'workspace/data/qa/elbow-v5-annotations/review.json'
            seed = (root / seed_key.removeprefix('workspace/')).read_bytes()
            review = (root / review_key.removeprefix('workspace/')).read_bytes()
            if (hashlib.sha256(seed + review).hexdigest() != report['reference_revision']
                    or hashlib.sha256(seed).hexdigest() != manifest['files'][seed_key]['sha256']
                    or hashlib.sha256(review).hexdigest() != manifest['files'][review_key]['sha256']):
                raise ValueError('Review changed during backup; run again for a consistent snapshot')
            archive.writestr('backup-manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2))
    verification = verify_archive(archive_path)
    (output / f'{archive_path.name}.sha256').write_text(
        f"{verification['archive_sha256']}  {archive_path.name}\n", encoding='utf-8')
    (output / 'verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
    (output / 'RESTORE.txt').write_text(RESTORE, encoding='utf-8')
    print(json.dumps({'backup_directory': str(output), 'archive': str(archive_path), **verification}, indent=2))
    return archive_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', type=Path, help='Verify an existing archive instead of creating one')
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify_archive(args.verify.resolve()), indent=2))
    else:
        create_backup()
