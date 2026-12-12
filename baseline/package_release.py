"""Package the photos and the synthetic defect images as GitHub release assets.

Run from baseline/ after a full evaluation with saved defects:

    python evaluate.py --photos ../photos --kicad-root ../kicad --out ../eval_out --jobs 4 --save-defects all
    python package_release.py --photos ../photos --eval ../eval_out --out ../release

It writes one folder per release. Upload each folder's files as the assets of
the release with the same tag, and paste the matching file from
release_notes/ as the release description.

  release/v1.0/          README and report images, and the report PDF
  release/data-v1/       photos_<design>.zip: the 180 analysed JPEGs, laid out as
                         photos/<design>/<board>/IMG_####.JPG (unzip at the repository root)
                         board_label_photos.zip: the one label ("title") shot per board
                         photos_manifest.csv: file, board, design, split, bytes, SHA-256
  release/synthetic-v1/  synthetic_defects_<design>.zip: eval_out/defects/ for that design
                         (clean registered image, each painted defect, and a copy with a red box)
                         defects_index.csv: one row per defect, with position, size and verdict
                         evaluation_results.zip: summary.json, summary.md, results.csv, roc.png, overlays/
  SHA256SUMS.txt in every folder.

The JPEGs are stored without recompression, so the zipped photos are
byte-identical to the originals. The DNG files are not included: the pipeline
uses only the JPEGs.
"""
import argparse
import csv
import hashlib
import os
import shutil
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as ev  # noqa: E402

TEST_BOARDS = {'1e', '1f', '2c', '3c', '4c', '5c'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_sums(folder):
    names = sorted(n for n in os.listdir(folder) if n != 'SHA256SUMS.txt')
    with open(os.path.join(folder, 'SHA256SUMS.txt'), 'w', newline='\n') as f:
        for n in names:
            f.write(f'{sha256(os.path.join(folder, n))}  {n}\n')


def zip_files(dest, items):
    """items: (source path, name inside the zip). Stored, not deflated: JPEGs do not compress."""
    with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for src, arc in items:
            z.write(src, arc)
    return os.path.getsize(dest)


def package_photos(photos_root, out):
    os.makedirs(out, exist_ok=True)
    analysed = ev.find_photos(photos_root)
    used = {os.path.normcase(os.path.abspath(p)) for p, _ in analysed}
    by_design, manifest = {}, []
    for path, label in analysed:
        rel = os.path.relpath(path, photos_root).replace('\\', '/')
        design_dir = rel.split('/')[0]
        by_design.setdefault(design_dir, []).append((path, 'photos/' + rel))
        manifest.append({'file': 'photos/' + rel, 'board': label, 'design': label[0],
                         'split': 'test' if label in TEST_BOARDS else 'val',
                         'bytes': os.path.getsize(path), 'sha256': sha256(path)})
    for design_dir, items in sorted(by_design.items()):
        size = zip_files(os.path.join(out, f'photos_{design_dir}.zip'), items)
        print(f'photos_{design_dir}.zip: {len(items)} photos, {size / 1e6:.0f} MB')
    titles = []
    for dirpath, _, files in os.walk(photos_root):
        for n in sorted(files):
            p = os.path.join(dirpath, n)
            if n.lower().endswith(('.jpg', '.jpeg')) and os.path.normcase(os.path.abspath(p)) not in used:
                hits = ev.LABEL_RE.findall(os.path.relpath(p, photos_root))
                lab = (hits[-1][0] + hits[-1][1].lower()) if hits else 'unlabelled'
                titles.append((p, f'board_label_photos/{lab}_{n}'))
    if titles:
        zip_files(os.path.join(out, 'board_label_photos.zip'), titles)
        print(f'board_label_photos.zip: {len(titles)} label shots')
    with open(os.path.join(out, 'photos_manifest.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(sorted(manifest, key=lambda r: r['file']))
    print(f'photos_manifest.csv: {len(manifest)} rows')
    write_sums(out)
    return len(manifest)


def package_synthetic(eval_dir, out):
    os.makedirs(out, exist_ok=True)
    ddir = os.path.join(eval_dir, 'defects')
    if not os.path.isdir(ddir):
        sys.exit(f'{ddir} not found: run evaluate.py with --save-defects all first')
    by_design = {}
    for n in sorted(os.listdir(ddir)):
        if n.lower().endswith('.jpg'):
            by_design.setdefault(n[0], []).append((os.path.join(ddir, n), 'eval_out/defects/' + n))
    for d, items in sorted(by_design.items()):
        size = zip_files(os.path.join(out, f'synthetic_defects_design{d}.zip'), items)
        print(f'synthetic_defects_design{d}.zip: {len(items)} images, {size / 1e6:.0f} MB')
    if os.path.exists(os.path.join(ddir, 'index.csv')):
        shutil.copy2(os.path.join(ddir, 'index.csv'), os.path.join(out, 'defects_index.csv'))
    items = [(os.path.join(eval_dir, n), 'eval_out/' + n) for n in ('summary.json', 'summary.md', 'results.csv', 'roc.png')
             if os.path.exists(os.path.join(eval_dir, n))]
    odir = os.path.join(eval_dir, 'overlays')
    if os.path.isdir(odir):
        items += [(os.path.join(odir, n), 'eval_out/overlays/' + n) for n in sorted(os.listdir(odir))]
    zip_files(os.path.join(out, 'evaluation_results.zip'), items)
    print(f'evaluation_results.zip: {len(items)} files')
    write_sums(out)


def package_figures(repo, out):
    os.makedirs(out, exist_ok=True)
    n = 0
    src = os.path.join(repo, 'readme_images')
    if os.path.isdir(src):
        for f in sorted(os.listdir(src)):
            shutil.copy2(os.path.join(src, f), os.path.join(out, f))
            n += 1
    pdf = os.path.join(repo, 'Project 3 Report IEEE.pdf')
    if os.path.exists(pdf):
        shutil.copy2(pdf, os.path.join(out, 'Project_3_Report_IEEE.pdf'))
        n += 1
    print(f'v1.0: {n} files')
    write_sums(out)


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(here)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--photos', default=os.path.join(repo, 'photos'))
    ap.add_argument('--eval', default=os.path.join(repo, 'eval_out'))
    ap.add_argument('--out', default=os.path.join(repo, 'release'))
    ap.add_argument('--only', choices=['figures', 'photos', 'synthetic'], help='build one release only')
    a = ap.parse_args(argv)
    if a.only in (None, 'figures'):
        package_figures(repo, os.path.join(a.out, 'v1.0'))
    if a.only in (None, 'photos'):
        package_photos(a.photos, os.path.join(a.out, 'data-v1'))
    if a.only in (None, 'synthetic'):
        package_synthetic(a.eval, os.path.join(a.out, 'synthetic-v1'))
    print(f'done: upload each folder in {a.out} to the GitHub release with the same tag')
    return 0


if __name__ == '__main__':
    sys.exit(main())
