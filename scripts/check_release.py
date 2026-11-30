"""Check a git repository before its first public push.

    python scripts/check_release.py [--repo .]

Looks at every commit reachable from any ref, every tag, every file in that
history, and the metadata inside PDFs and images. Fails (exit 1) on:

* author, committer or tagger emails that are not GitHub noreply addresses
  (a user's or a GitHub bot's), or another pattern passed with --allow-email;
* email addresses in commit messages or files outside that allow-list;
* home-directory paths, private-key blocks or common token prefixes in files;
* PDF document info or XMP metadata containing an email or a local path, and
  PDFs with embedded files or JavaScript;
* PNG/JPEG text chunks, EXIF or XMP metadata;
* archives and files larger than --max-mb.
"""

import argparse
import io
import re
import subprocess
import sys

DEFAULT_ALLOWED_EMAILS = [
    r"\d+\+[A-Za-z0-9-]+(\[bot\])?@users\.noreply\.github\.com",
    r"noreply@github\.com",
    r"noreply@anthropic\.com",
]
EMAIL = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
LOCAL_PATH = re.compile(rb"(/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|[A-Za-z]:[\\/]+Users[\\/]+[A-Za-z0-9._ -]+)")
SECRETS = re.compile(rb"(-----BEGIN [A-Z ]*PRIVATE KEY-----|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
                     rb"|AKIA[0-9A-Z]{16}|xox[abprs]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9]{20,})")
ARCHIVES = (".zip", ".tar", ".gz", ".tgz", ".7z", ".rar", ".bz2", ".xz")
IMAGES = (".png", ".jpg", ".jpeg")
ALLOWED_IMAGE_INFO = {"dpi", "gamma", "transparency", "jfif", "jfif_version", "jfif_unit", "jfif_density",
                      "progressive", "progression", "adobe", "adobe_transform"}


def git(repo, *args, binary=False):
    out = subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True)
    return out.stdout if binary else out.stdout.decode("utf-8", "replace")


class Checker:
    def __init__(self, repo, allowed, max_mb):
        self.repo = repo
        self.allowed = [re.compile(p.encode()) for p in allowed]
        self.max_bytes = int(max_mb * 1024 * 1024)
        self.problems = []
        self.notes = []
        self.details = []

    def ok_email(self, email):
        email = email if isinstance(email, bytes) else email.encode()
        return any(p.fullmatch(email) for p in self.allowed)

    def fail(self, msg):
        self.problems.append(msg)

    def check_commits(self):
        log = git(self.repo, "log", "--all", "--format=%H%x00%an%x00%ae%x00%cn%x00%ce%x00%B%x1e")
        commits = [c.strip("\n") for c in log.split("\x1e") if c.strip()]
        for entry in commits:
            sha, an, ae, cn, ce, body = entry.split("\x00", 5)
            for role, name, email in (("author", an, ae), ("committer", cn, ce)):
                if not self.ok_email(email):
                    self.fail(f"commit {sha[:12]}: {role} email is not allowed ({name})")
            for email in EMAIL.findall(body.encode()):
                if not self.ok_email(email):
                    self.fail(f"commit {sha[:12]}: message contains a non-allowed email address")
        self.notes.append(f"{len(commits)} commit(s) reachable from {len(self.refs())} ref(s)")

    def refs(self):
        return [r for r in git(self.repo, "for-each-ref", "--format=%(refname)").split() if r]

    def check_tags(self):
        tags = git(self.repo, "for-each-ref", "refs/tags", "--format=%(refname:short)%00%(objecttype)%00%(taggeremail)")
        count = 0
        for line in tags.splitlines():
            if not line:
                continue
            count += 1
            name, kind, email = line.split("\x00")
            if kind == "tag" and not self.ok_email(email.strip("<>")):
                self.fail(f"tag {name}: tagger email is not allowed")
        self.notes.append(f"{count} tag(s)")

    def blobs(self):
        listing = git(self.repo, "rev-list", "--objects", "--all")
        seen = {}
        for line in listing.splitlines():
            parts = line.split(" ", 1)
            if len(parts) == 2 and parts[0] not in seen:
                seen[parts[0]] = parts[1]
        batch = subprocess.run(["git", "-C", self.repo, "cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)"],
                               input="\n".join(seen).encode(), capture_output=True, check=True).stdout.decode()
        for line in batch.splitlines():
            sha, kind, size = line.split()
            if kind == "blob":
                yield sha, seen[sha], int(size)

    def check_files(self):
        count = 0
        for sha, path, size in self.blobs():
            count += 1
            lower = path.lower()
            if size > self.max_bytes:
                self.fail(f"{path}: {size / 1048576:.1f} MB exceeds --max-mb")
                continue
            if lower.endswith(ARCHIVES):
                self.fail(f"{path}: archive files are not allowed in the public history")
            data = git(self.repo, "cat-file", "blob", sha, binary=True)
            if lower.endswith((".pth", ".pt")):
                data = self.checkpoint_text(path, data)
            for email in set(EMAIL.findall(data)):
                if not self.ok_email(email) and not lower.endswith(IMAGES):
                    self.fail(f"{path}: contains a non-allowed email address")
                    break
            if LOCAL_PATH.search(data):
                self.fail(f"{path}: contains a home-directory path")
            if SECRETS.search(data):
                self.fail(f"{path}: contains what looks like a key or token")
            if lower.endswith(".pdf"):
                self.check_pdf(path, data)
            elif lower.endswith(IMAGES):
                self.check_image(path, data)
        self.notes.append(f"{count} file version(s) scanned")

    def checkpoint_text(self, path, data):
        """Return the pickled metadata of a PyTorch zip checkpoint.

        Tensor storage is raw floats, so only the pickle is scanned for text.
        """
        import zipfile

        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                return b"".join(zf.read(n) for n in zf.namelist() if n.endswith(".pkl"))
        except zipfile.BadZipFile:
            self.fail(f"{path}: not a zip-format PyTorch checkpoint")
            return b""

    def check_pdf(self, path, data):
        from pypdf import PdfReader

        try:
            reader = PdfReader(io.BytesIO(data))
            info = {k: str(v) for k, v in (reader.metadata or {}).items()}
            root = reader.trailer["/Root"]
            xmp = root.get("/Metadata")
            xmp_bytes = xmp.get_object().get_data() if xmp is not None else b""
            names = root.get("/Names")
            names = names.get_object() if names is not None else {}
        except Exception as exc:
            self.fail(f"{path}: unreadable PDF ({type(exc).__name__})")
            return
        joined = " ".join(info.values()).encode() + xmp_bytes
        if EMAIL.search(joined) or LOCAL_PATH.search(joined):
            self.fail(f"{path}: PDF metadata contains an email or local path")
        if "/EmbeddedFiles" in names or "/JavaScript" in names or "/OpenAction" in root:
            self.fail(f"{path}: PDF has embedded files, JavaScript or an open action")
        self.details.append(f"{path}: PDF info {info or '{}'}; XMP {'present' if xmp_bytes else 'none'}")

    def check_image(self, path, data):
        from PIL import Image

        try:
            with Image.open(io.BytesIO(data)) as im:
                keys = set(im.info) - ALLOWED_IMAGE_INFO
                exif = im.getexif()
        except Exception as exc:
            self.fail(f"{path}: unreadable image ({type(exc).__name__})")
            return
        if keys or len(exif):
            self.fail(f"{path}: image carries metadata ({', '.join(sorted(keys)) or 'EXIF'})")

    def run(self):
        self.check_commits()
        self.check_tags()
        self.check_files()
        return not self.problems


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check a repository's history and files before publishing.")
    parser.add_argument("--repo", default=".")
    parser.add_argument("--allow-email", action="append", default=[],
                        help="extra regex for allowed emails (full match)")
    parser.add_argument("--max-mb", type=float, default=50.0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    checker = Checker(args.repo, DEFAULT_ALLOWED_EMAILS + args.allow_email, args.max_mb)
    ok = checker.run()
    for note in checker.notes + (checker.details if args.verbose else []):
        print(f"  {note}")
    for problem in checker.problems:
        print(f"FAIL {problem}")
    print("release check passed" if ok else f"release check failed: {len(checker.problems)} problem(s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
