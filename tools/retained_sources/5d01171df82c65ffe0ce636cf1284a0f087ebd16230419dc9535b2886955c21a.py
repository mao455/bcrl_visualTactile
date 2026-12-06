import hashlib
import json
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import tarfile
from zoneinfo import ZoneInfo


PROJECT = Path(__file__).resolve().parents[3]
OUTPUT = Path(__file__).resolve().parent
EVIDENCE = PROJECT / "research_docs/evidence/tight_entry_phase_20261121_01"
COMMIT = "17103b4fa93da840c7637ee65245ae7a302f8f59"
ARCHIVE = OUTPUT / "github_17103b4.tar.gz"
manifest_path = "research_docs/evidence/tight_entry_phase_20261121_01/publication_manifest.json"
manifest = json.loads((PROJECT / manifest_path).read_text())
expected = {row["path"]: row for row in manifest["files"]}
expected[manifest_path] = {"bytes": (PROJECT / manifest_path).stat().st_size,
                           "sha256": hashlib.sha256((PROJECT / manifest_path).read_bytes()).hexdigest()}
deleted = json.loads((EVIDENCE / "cleanup/tracked_deletions.json").read_text())
deleted_paths = {row["path"] for row in deleted["files"]}
verified = set()
downloaded = OUTPUT / "downloaded_publication_files"
with tarfile.open(ARCHIVE, "r|gz") as archive:
    for member in archive:
        relative = member.name.partition("/")[2]
        assert relative not in deleted_paths, relative
        if relative not in expected:
            continue
        assert member.isfile(), relative
        content = archive.extractfile(member).read()
        row = expected[relative]
        assert len(content) == row["bytes"], relative
        assert hashlib.sha256(content).hexdigest() == row["sha256"], relative
        assert not Path(relative).is_absolute() and ".." not in Path(relative).parts
        target = downloaded / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        verified.add(relative)
assert verified == expected.keys(), sorted(expected.keys() - verified)
verification = subprocess.run([sys.executable, str(downloaded / "research_docs/evidence/tight_entry_phase_20261121_01/verify_published.py")],
                              cwd=downloaded, capture_output=True, text=True, check=True)
sha = hashlib.sha256()
with ARCHIVE.open("rb") as handle:
    for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
        sha.update(block)
receipt = {"observed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
           "repository": "mao455/bcrl_visualTactile", "branch": "feature/tight-state-foundation",
           "verified_content_commit": COMMIT, "download": "gh api repos/mao455/bcrl_visualTactile/tarball/" + COMMIT,
           "archive_bytes": ARCHIVE.stat().st_size, "archive_sha256": sha.hexdigest(),
           "publication_payload_files_verified": len(manifest["files"]),
           "publication_manifest_itself_verified": True, "deleted_tracked_paths_absent": len(deleted_paths),
           "all_publication_files_byte_identical_to_local": True,
           "verification_run_from_downloaded_files_only": json.loads(verification.stdout),
           "receipt_commit_is_metadata_only": True}
(OUTPUT / "remote_readback.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
(EVIDENCE / "remote_readback.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(receipt, ensure_ascii=False, indent=2))
