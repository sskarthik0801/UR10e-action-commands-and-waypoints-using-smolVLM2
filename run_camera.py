"""Live pipeline: Keyence IV3 -> FTP upload to this PC -> SmolVLM2 -> results/.

The IV3 has no webcam-style video stream. Instead it can push each captured
image to an FTP server. This script *is* that FTP server: every image the IV3
uploads is classified right away and the result saved as JSON in results/.

    python run_camera.py                  # listen for IV3 uploads
    python run_camera.py --watch-only     # no FTP; just classify files dropped in incoming/
"""
import argparse
import json
import queue
import threading
import time
from pathlib import Path

from classify import MODEL_ID, TableClassifier

HERE = Path(__file__).parent
INCOMING = HERE / "incoming"
RESULTS = HERE / "results"
IMAGE_EXTS = {".bmp", ".jpg", ".jpeg", ".png"}

jobs = queue.Queue()


def start_ftp_server(port, user, password):
    from pyftpdlib.authorizers import DummyAuthorizer
    from pyftpdlib.handlers import FTPHandler
    from pyftpdlib.servers import FTPServer

    class Handler(FTPHandler):
        def on_file_received(self, file):  # called when the IV3 finishes uploading
            if Path(file).suffix.lower() in IMAGE_EXTS:
                jobs.put(Path(file))

    auth = DummyAuthorizer()
    auth.add_user(user, password, str(INCOMING), perm="elradfmwMT")  # full write access
    Handler.authorizer = auth
    Handler.passive_ports = range(60000, 60100)
    server = FTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"[ftp] listening on port {port}  user={user}  saving to {INCOMING}")


def watch_folder():
    """Fallback: pick up any image that appears in incoming/ (e.g. copied by hand)."""
    seen = set(INCOMING.rglob("*"))
    while True:
        time.sleep(0.5)
        for f in INCOMING.rglob("*"):
            if f not in seen and f.suffix.lower() in IMAGE_EXTS:
                time.sleep(0.2)  # let the copy finish
                jobs.put(f)
            seen.add(f)


def delete_old_images(keep):
    """The IV3 uploads ~1-2 images/s; keep only the newest `keep` so the disk doesn't fill."""
    images = sorted((f for f in INCOMING.rglob("*") if f.suffix.lower() in IMAGE_EXTS),
                    key=lambda f: f.stat().st_mtime)
    for f in images[:-keep]:
        f.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=2121)
    p.add_argument("--user", default="iv3")
    p.add_argument("--password", default="iv3pass")
    p.add_argument("--watch-only", action="store_true")
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--keep", type=int, default=200, help="how many recent images to keep on disk")
    p.add_argument("--receive-only", action="store_true",
                   help="just save camera images (for calibrate.py / go_to.py), no classification")
    args = p.parse_args()

    INCOMING.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    if args.receive_only:
        start_ftp_server(args.port, args.user, args.password)
        while True:
            time.sleep(5)
            delete_old_images(args.keep)
    clf = TableClassifier(args.model)  # load the model once, before images arrive

    if args.watch_only:
        threading.Thread(target=watch_folder, daemon=True).start()
        print(f"[watch] drop images into {INCOMING}")
    else:
        start_ftp_server(args.port, args.user, args.password)

    while True:
        img = jobs.get()
        skipped = 0
        while not jobs.empty():  # camera is faster than the model: only classify the newest image
            img = jobs.get()
            skipped += 1
        delete_old_images(args.keep)
        t0 = time.time()
        result = clf.classify(img)
        # IV3 numbers files per subfolder (IV00001/0000/00000.jpeg), so keep the folders in the name
        out = RESULTS / ("_".join(img.relative_to(INCOMING).with_suffix("").parts) + ".json")
        out.write_text(json.dumps(result, indent=2))
        summary = ", ".join(f"{o['category']}({o['text'].split(' - ')[0]})" for o in result["objects"])
        print(f"[{time.time() - t0:.1f}s] {img.name} (skipped {skipped}): {summary or 'nothing found'}")


if __name__ == "__main__":
    main()
