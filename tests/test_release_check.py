import io
import os
import subprocess
import sys

from PIL import Image, PngImagePlugin

from conftest import ROOT

SCRIPT = os.path.join(ROOT, "scripts", "check_release.py")
NOREPLY = "12345+someone@users.noreply.github.com"
PRIVATE = "someone" + "@" + "example.org"  # built at runtime so this file passes the check itself


def make_repo(path, email, files):
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    for name, data in files.items():
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    env = dict(os.environ, GIT_AUTHOR_NAME="Someone", GIT_AUTHOR_EMAIL=email,
               GIT_COMMITTER_NAME="Someone", GIT_COMMITTER_EMAIL=email)
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(path), "-c", "commit.gpgsign=false", "commit", "-q", "-m", "init"],
                   check=True, env=env)


def check(path):
    proc = subprocess.run([sys.executable, SCRIPT, "--repo", str(path)], capture_output=True, text=True)
    return proc.returncode, proc.stdout


def png(text_chunk=None):
    buf = io.BytesIO()
    info = PngImagePlugin.PngInfo()
    if text_chunk:
        info.add_text("Comment", text_chunk)
    Image.new("L", (8, 8), 255).save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()


def test_clean_repo_passes(tmp_path):
    make_repo(tmp_path, NOREPLY, {"a.txt": b"hello\n", "p.png": png()})
    code, out = check(tmp_path)
    assert code == 0, out


def test_private_author_email_fails(tmp_path):
    make_repo(tmp_path, PRIVATE, {"a.txt": b"hello\n"})
    code, out = check(tmp_path)
    assert code == 1 and "author email is not allowed" in out
    assert PRIVATE not in out  # the report names the problem without repeating the address


def test_email_path_archive_and_png_text_fail(tmp_path):
    files = {
        "notes.txt": f"contact {PRIVATE}\n".encode(),
        "conf.py": b"DATA = '/home/" + b"alice/data'\n",
        "data.zip": b"PK\x05\x06" + b"\0" * 18,
        "page.png": png("rendered on alice-laptop"),
    }
    make_repo(tmp_path, NOREPLY, files)
    code, out = check(tmp_path)
    assert code == 1
    for expected in ("notes.txt: contains a non-allowed email", "conf.py: contains a home-directory path",
                     "data.zip: archive files", "page.png: image carries metadata"):
        assert expected in out, out


def test_removed_file_still_found_in_history(tmp_path):
    make_repo(tmp_path, NOREPLY, {"old.txt": f"{PRIVATE}\n".encode()})
    (tmp_path / "old.txt").unlink()
    env = dict(os.environ, GIT_AUTHOR_NAME="S", GIT_AUTHOR_EMAIL=NOREPLY, GIT_COMMITTER_NAME="S",
               GIT_COMMITTER_EMAIL=NOREPLY)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-qam", "remove"], check=True, env=env)
    code, out = check(tmp_path)
    assert code == 1 and "old.txt" in out


def test_pdf_metadata_email_fails(tmp_path):
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, invariant=1)
    c.setAuthor(PRIVATE)
    c.drawString(72, 720, "x")
    c.save()
    make_repo(tmp_path, NOREPLY, {"doc.pdf": buf.getvalue()})
    code, out = check(tmp_path)
    assert code == 1 and "doc.pdf: PDF metadata contains an email" in out


def test_checkpoint_pickle_is_scanned(tmp_path):
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("m/data.pkl", b"record " + PRIVATE.encode())
        zf.writestr("m/data/0", bytes(range(256)) * 64)
    make_repo(tmp_path, NOREPLY, {"weights/m.pth": buf.getvalue()})
    code, out = check(tmp_path)
    assert code == 1 and "weights/m.pth: contains a non-allowed email" in out


def test_github_bot_noreply_is_allowed(tmp_path):
    make_repo(tmp_path, "41898282+github-actions[bot]@users.noreply.github.com", {"a.txt": b"x\n"})
    code, out = check(tmp_path)
    assert code == 0, out
