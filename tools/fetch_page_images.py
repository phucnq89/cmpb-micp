"""Collect the images shown on a list of web pages (candidate host images of a web-published source).

Some sources of the first submission publish their cases as web pages, not as an archive (the case
collections of the LITFL medical library: CT and X-ray).  This tool downloads the images of such pages
into one folder, so that they can be screened (tools/contact_sheet.py) and imported
(experiments/e0_import.py) on the server.  It only collects files: which images enter the dataset is
decided afterwards by the author.

    # 1. look first: three pages, nothing is stored
    python tools/fetch_page_images.py --out RAW/litfl-ct --index https://litfl.com/top-100/ct-scans/ \\
        --link-regex '/ct-case-\\d+/?$' --limit 3 --dry-run
    # 2. collect
    python tools/fetch_page_images.py --out RAW/litfl-ct --index https://litfl.com/top-100/ct-scans/ \\
        --link-regex '/ct-case-\\d+/?$'
    # other ways to name the pages
    python tools/fetch_page_images.py --out DIR --pattern 'https://litfl.com/ct-case-{:03d}/' --range 1 107
    python tools/fetch_page_images.py --out DIR --pages pages.txt          (one address per line)

For every page, the images referenced in the article are collected (img src, lazy-loading attributes,
srcset, links to image files).  The full-size file is preferred to its thumbnails, only images hosted
by the site of the page are kept (an embedded image of another site has another licence), and images
whose shorter side is below --min-side are dropped.  A file is stored as <page-slug>__<nn>.<ext>, so
that  --group-regex '^(<prefix>-\\d+)'  of e0_import keeps one image per page.  An image that appears
on several pages is a site element, not a case image: it is moved to the folder <out>-shared.

sources.csv lists, for every stored file, the page, the address of the image, its checksum and its
size; pages.csv lists the pages that were processed.  robots.txt is honoured, requests are spaced by
--delay seconds, and a page that was already processed is skipped, so the command can be repeated.

Only NumPy and OpenCV are needed (requirements.txt).
"""
import argparse
import csv
import hashlib
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser

import cv2
import numpy as np

IMG_PATH = re.compile(r"\.(jpe?g|png|webp|bmp|tiff?)$", re.I)
NOT_CONTENT = re.compile(r"(?:^|[^a-z])(gravatar|avatar|logo|icon|emoji|sprite|badge|placeholder|spinner)(?:[^a-z]|$)"
                         r"|/themes/|/plugins/", re.I)     # whole words only: "silicone" is not an icon
SIZE_SUFFIX = re.compile(r"-\d{2,5}x\d{2,5}(?=\.[A-Za-z]+$)")
PHOTON = re.compile(r"^i\d\.wp\.com$", re.I)                   # image proxy of WordPress sites: i0.wp.com/<site>/<path>
ARTICLE = re.compile(r"(entry-content|post-content|article-content|single-content|post-body)", re.I)
KEEP_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")   # the formats read by experiments/e0_import.py
SOURCE_FIELDS = ["file", "page_url", "image_url", "sha256", "width", "height", "bytes", "note"]
PAGE_FIELDS = ["page_url", "status", "images", "date"]
AGENT = "Mozilla/5.0 (compatible; cmpb-dataset-builder/1.0; academic research; one request per delay)"


class _Page(HTMLParser):
    """Links and image addresses of one HTML page, in document order.

    images holds (address, inside the article).  The article is the element whose class names the
    content of a post (WordPress: entry-content), or an <article> element; navigation, side bars,
    related posts and the footer lie outside of it."""

    def __init__(self, base):
        super().__init__(convert_charrefs=True)
        self.base, self.links, self.images, self.open = base, [], [], []      # open: [tag, depth] of article elements

    def _abs(self, value):
        value = (value or "").strip()
        if not value or value.startswith(("data:", "javascript:", "#", "mailto:")):
            return ""
        return urllib.parse.urljoin(self.base, value)

    def handle_starttag(self, tag, attrs):
        a = {k.lower(): (v or "") for k, v in attrs}
        for item in self.open:
            if item[0] == tag:
                item[1] += 1
        if tag == "article" or (tag in ("div", "section", "main") and ARTICLE.search(a.get("class", ""))):
            self.open.append([tag, 1])
        inside = bool(self.open)
        if tag == "a":
            u = self._abs(a.get("href"))
            if u:
                self.links.append(u)
                if IMG_PATH.search(urllib.parse.urlsplit(u).path):
                    self.images.append((u, inside))
        elif tag in ("img", "source"):
            for key in ("data-orig-file", "data-large-file", "data-full-url", "data-src", "data-lazy-src", "data-original",
                        "src"):
                u = self._abs(a.get(key))
                if u:
                    self.images.append((u, inside))
            for key in ("data-srcset", "data-lazy-srcset", "srcset"):
                for part in a.get(key, "").split(","):
                    u = self._abs(part.strip().split(" ")[0])
                    if u:
                        self.images.append((u, inside))

    def handle_endtag(self, tag):
        for item in self.open:
            if item[0] == tag:
                item[1] -= 1
        self.open = [item for item in self.open if item[1] > 0]

    def article_images(self):
        inside = [u for u, flag in self.images if flag]
        return inside if inside else [u for u, _ in self.images]


def _site(host):
    return host.lower().split(":")[0].removeprefix("www.")


def _identity(url, page_host, extra_hosts):
    """(key, direct address) of an image of the site of the page; ("", "") for any other address.

    Thumbnails (name-300x200.jpg), proxied copies (i0.wp.com/<site>/...) and query strings lead to the
    same key, so that every image is stored once, and the direct address is the full-size file."""
    s = urllib.parse.urlsplit(url)
    host, path = s.netloc, s.path
    if PHOTON.match(_site(host)):
        first, _, rest = path.lstrip("/").partition("/")
        host, path = first, "/" + rest
    if not IMG_PATH.search(path) or NOT_CONTENT.search(path):
        return "", ""
    if _site(host) != _site(page_host) and _site(host) not in extra_hosts:
        return "", ""
    full = SIZE_SUFFIX.sub("", path)
    scheme = s.scheme if s.scheme in ("http", "https") else "https"
    return _site(host) + full.lower(), urllib.parse.urlunsplit((scheme, host, full, "", ""))


def _robots(text):
    """(rules, crawl delay) of the group  User-agent: *.  A rule is (length, allow, compiled pattern)."""
    rules, delay, active, in_agents = [], 0.0, False, False
    for line in text.splitlines():
        key, _, value = line.split("#")[0].partition(":")
        key, value = key.strip().lower(), value.strip()
        if key == "user-agent":
            active = (value == "*") or (in_agents and active)
            in_agents = True
        elif key in ("allow", "disallow", "crawl-delay"):
            in_agents = False
            if not active or not value:
                continue
            if key == "crawl-delay":
                try:
                    delay = max(delay, float(value))
                except ValueError:
                    pass
                continue
            rx = re.escape(value).replace(r"\*", ".*")
            rx = rx[:-2] + "$" if rx.endswith(r"\$") else rx
            rules.append((len(value), key == "allow", re.compile(rx)))
    return rules, delay


class _Net:
    def __init__(self, delay, agent):
        self.delay, self.agent, self.last, self.robots = delay, agent, 0.0, {}

    def get(self, url, accept="*/*", tries=3):
        """(status, body).  status 0 stands for a network error; the body then holds the message."""
        for attempt in range(tries):
            wait = self.delay - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            try:
                req = urllib.request.Request(url, headers={"User-Agent": self.agent, "Accept": accept})
                with urllib.request.urlopen(req, timeout=40) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt + 1 < tries:
                    time.sleep(5 * (attempt + 1))
                    continue
                return e.code, b""
            except Exception as e:                      # timeout, connection reset, DNS
                if attempt + 1 < tries:
                    time.sleep(5 * (attempt + 1))
                    continue
                return 0, str(e).encode()
        return 0, b""

    def allowed(self, url):
        """robots.txt of the site, read once.  A site whose robots.txt cannot be read is not crawled."""
        s = urllib.parse.urlsplit(url)
        root = "%s://%s" % (s.scheme, s.netloc)
        if root not in self.robots:
            status, body = self.get(root + "/robots.txt", "text/plain")
            if status == 200:
                self.robots[root], delay = _robots(body.decode("utf-8", "replace"))
                if delay > self.delay:
                    print("[fetch] robots.txt asks for %.0f s between requests" % delay)
                    self.delay = delay
            elif status in (404, 410):
                self.robots[root] = []
            else:
                raise SystemExit("[fetch] robots.txt of %s could not be read (status %s): nothing was downloaded.\n"
                                 "        Open a page of the site in a browser.  If it is shown there, the site refuses\n"
                                 "        automatic requests: collect the images by hand." % (root, status))
        target = (s.path or "/") + ("?" + s.query if s.query else "")
        best = None
        for length, allow, rx in self.robots[root]:
            if rx.match(target) and (best is None or (length, allow) > best):
                best = (length, allow)
        return best is None or best[1]


def _rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _append(path, fields, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(row)


def _slug(url):
    parts = [q for q in urllib.parse.urlsplit(url).path.split("/") if q]
    return re.sub(r"[^A-Za-z0-9_-]+", "-", parts[-1] if parts else "page").strip("-").lower() or "page"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="folder of the collected images (created when missing)")
    p.add_argument("--index", help="page that links to the case pages")
    p.add_argument("--link-regex", default="", help="with --index: regular expression that the address of a case page matches")
    p.add_argument("--pattern", help="address with one number field, e.g. 'https://site/ct-case-{:03d}/'")
    p.add_argument("--range", nargs=2, type=int, metavar=("FIRST", "LAST"), help="with --pattern: first and last number")
    p.add_argument("--pages", help="text file with one page address per line")
    p.add_argument("--limit", type=int, default=0, help="process at most this number of pages (0 = all)")
    p.add_argument("--min-side", type=int, default=400, help="drop images whose shorter side is smaller (pixels)")
    p.add_argument("--max-per-page", type=int, default=12, help="store at most this number of images of one page")
    p.add_argument("--allow-host", action="append", default=[], help="additional host whose images are kept")
    p.add_argument("--delay", type=float, default=1.5, help="seconds between two requests (at least 0.5)")
    p.add_argument("--agent", default=AGENT, help="User-Agent header of the requests")
    p.add_argument("--force", action="store_true", help="process again the pages listed in pages.csv")
    p.add_argument("--dry-run", action="store_true", help="list the pages and their images; store nothing")
    a = p.parse_args()
    net = _Net(max(a.delay, 0.5), a.agent)
    extra = {_site(h) for h in a.allow_host}

    pages = []
    if a.pages:
        with open(a.pages, encoding="utf-8") as f:
            pages += [line.strip() for line in f if line.strip() and not line.startswith("#")]
    if a.pattern:
        if not a.range:
            p.error("--pattern needs --range FIRST LAST")
        pages += [a.pattern.format(i) for i in range(a.range[0], a.range[1] + 1)]
    if a.index:
        if not a.link_regex:
            p.error("--index needs --link-regex")
        if not net.allowed(a.index):
            raise SystemExit("[fetch] robots.txt does not allow %s" % a.index)
        status, body = net.get(a.index, "text/html")
        if status != 200:
            raise SystemExit("[fetch] index page: status %s for %s" % (status, a.index))
        idx = _Page(a.index)
        idx.feed(body.decode("utf-8", "replace"))
        home = _site(urllib.parse.urlsplit(a.index).netloc)
        found = sorted({u.split("#")[0] for u in idx.links if re.search(a.link_regex, u.split("#")[0].split("?")[0])
                        and _site(urllib.parse.urlsplit(u).netloc) == home})
        print("[fetch] %d page address(es) on the index page match %r" % (len(found), a.link_regex))
        pages += found
    pages = list(dict.fromkeys(pages))
    if not pages:
        p.error("no page: give --index, --pattern or --pages")

    os.makedirs(a.out, exist_ok=True)
    src_csv, page_csv = os.path.join(a.out, "sources.csv"), os.path.join(a.out, "pages.csv")
    done = set() if a.force else {r["page_url"] for r in _rows(page_csv) if r.get("status") == "200"}
    owner = {r["sha256"]: (r["file"], r["page_url"]) for r in _rows(src_csv)}
    on_pages, n_pages, n_img, problems = {}, 0, 0, []
    for page in pages:
        if a.limit and n_pages >= a.limit:
            break
        if page in done:
            continue
        if not net.allowed(page):
            print("[fetch] robots.txt does not allow %s: skipped" % page)
            continue
        n_pages += 1
        status, body = net.get(page, "text/html")
        if status != 200:
            problems.append("%s: status %s" % (page, status))
            print("[fetch] %s: status %s" % (page, status))
            if not a.dry_run:
                _append(page_csv, PAGE_FIELDS, {"page_url": page, "status": status, "images": 0,
                                                "date": time.strftime("%Y-%m-%d")})
            continue
        doc = _Page(page)
        doc.feed(body.decode("utf-8", "replace"))
        host = urllib.parse.urlsplit(page).netloc
        variants = {}                                          # key -> addresses, the direct full-size address first
        for u in doc.article_images():
            key, direct = _identity(u, host, extra)
            if key:
                v = variants.setdefault(key, [direct])
                if u.split("?")[0] not in v:
                    v.append(u.split("?")[0])
        slug, kept = _slug(page), 0
        print("[fetch] %s: %d image(s) of the site in the article" % (page, len(variants)))
        for key, urls in variants.items():
            if kept >= a.max_per_page:
                break
            if a.dry_run:
                print("        %s" % urls[0])
                continue
            for u in urls:
                status_i, data = net.get(u, "image/jpeg,image/png,image/*;q=0.8")
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED) if status_i == 200 and data else None
                if img is not None:
                    break
            else:
                continue                                       # no variant could be read
            h, w = img.shape[:2]
            if min(h, w) < a.min_side:
                continue
            sha = hashlib.sha256(data).hexdigest()
            if sha in owner:
                if owner[sha][1] != page:
                    on_pages.setdefault(sha, {owner[sha][1]}).add(page)
                continue
            ext = os.path.splitext(urllib.parse.urlsplit(u).path)[1].lower()
            note = ""
            if ext not in KEEP_EXT:                            # e.g. WebP: stored as PNG, which e0_import reads
                ok, enc = cv2.imencode(".png", img)
                if not ok:
                    continue
                data, note, ext = enc.tobytes(), "converted from %s to png" % ext.lstrip("."), ".png"
            kept += 1
            name = "%s__%02d%s" % (slug, kept, ext)
            with open(os.path.join(a.out, name), "wb") as f:
                f.write(data)
            owner[sha] = (name, page)
            n_img += 1
            _append(src_csv, SOURCE_FIELDS, {"file": name, "page_url": page, "image_url": u, "sha256": sha, "width": w,
                                             "height": h, "bytes": len(data), "note": note})
        if not a.dry_run:
            _append(page_csv, PAGE_FIELDS, {"page_url": page, "status": 200, "images": kept, "date": time.strftime("%Y-%m-%d")})
            if kept == 0:
                problems.append("%s: no image kept (video only, small images, or images of another site)" % page)

    if on_pages and not a.dry_run:                             # site elements: out of the folder of candidates
        shared_dir = a.out.rstrip("/") + "-shared"
        os.makedirs(shared_dir, exist_ok=True)
        rows = _rows(src_csv)
        for r in rows:
            if r["sha256"] in on_pages and os.path.exists(os.path.join(a.out, r["file"])):
                shutil.move(os.path.join(a.out, r["file"]), os.path.join(shared_dir, r["file"]))
                r["note"] = ("%s; " % r["note"] if r["note"] else "") + "on %d pages, moved to %s" % (
                    len(on_pages[r["sha256"]]), os.path.basename(shared_dir))
                print("[fetch] %s appears on %d pages: moved to %s" % (r["file"], len(on_pages[r["sha256"]]), shared_dir))
        _write(src_csv, SOURCE_FIELDS, rows)
    print("[fetch] pages processed: %d; images stored: %d; folder: %s" % (n_pages, n_img, a.out))
    for line in problems[:40]:
        print("[fetch] check: %s" % line)
    if not a.dry_run and n_img:
        print("[fetch] next:  python tools/contact_sheet.py %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
