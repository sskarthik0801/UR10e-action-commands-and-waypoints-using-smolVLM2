# Keyence IV3 + SmolVLM2 + UR robot: find, measure, and approach table objects

A Keyence IV3 camera mounted on a UR arm (UR5 / UR10e) looks at a table. Objects are located from
a plain-English description (Grounding DINO + SmolVLM2), measured from the top and the side,
and the arm moves to them. Robot control runs over `ur_rtde`, with no ROS.

```
IV3 camera --(Ethernet, FTP upload)--> run_camera.py --> incoming/
                                                       |
     "water bottle" --> locate.py (Grounding DINO + SmolVLM2 check) --> pixel
                                                       |
             home.json calibration (pixel -> metres) --> robot.py (ur_rtde) --> UR arm
```

## Repository layout

| File | What it does | Moves robot? |
|---|---|---|
| `setup.sh` | Creates `.venv` and installs everything | no |
| `requirements.txt` | Python dependencies (PyTorch is installed separately, see below) | |
| `config.json` | Robot IP, speeds, heights, gripper parameters | |
| `run_camera.py` | FTP server that receives IV3 images, and can optionally classify them | no |
| `classify.py` | SmolVLM2: lists objects in an image and assigns categories | no |
| `locate.py IMG "query"` | Finds an object's bounding box from a text description | no |
| `robot.py` | Connection check: prints the current pose | no |
| `home.py` | Saves HOME and calibrates pixels to metres, plus the table depth (`home.json`) | small nudges |
| `workspace.py` | Records the space the arm may use while you hand-guide it (`workspace.json`) | **no** (freedrive) |
| `go_to.py "query"` | Centers the camera over the object | yes, asks y/N |
| `measure.py "query"` | Searches, centers, measures from the top and side, plans the grip, then approaches | yes, asks y/N |
| `gripper.py` | Grip-force planning and a dummy gripper that only logs commands | no |
| `chat.py` | Plain-English interactive console for all of the above | yes, asks y/N |
| `calibrate.py`, `go_to_pointer.py` | Older pointer-based calibration and move (kept for reference) | |
| `HANDOFF_windows.md` | Notes for configuring the IV3 in IV3-Navigator (Windows only) | |
| `pictures.zip` | Sample and captured images (`incoming/`, `samples/`, debug `.jpg` files) | |

## 1. Install

```bash
git clone <this repo> keyence_vla && cd keyence_vla
./setup.sh                      # PyTorch for CUDA 12.8, plus requirements.txt, plus the SmolVLM2 download
source .venv/bin/activate       # in every new terminal
unzip pictures.zip              # restores incoming/, samples/ and the example images
```

For a manual install: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`,
then `pip install -r requirements.txt`.
Tested with torch 2.11 (cu128), transformers 5.20, ur_rtde 1.6.5, opencv 5.0, and Python 3 on Ubuntu.

## 2. Try it without hardware

```bash
python classify.py samples/bottle.jpg          # object list + category
python locate.py samples/bottle.jpg "bottle"   # bounding box, writes an annotated image
```
To add categories, edit `CATEGORIES` at the top of `classify.py`.
For better accuracy (and about 3x slower), add `--model HuggingFaceTB/SmolVLM2-2.2B-Instruct`.

## 3. Network

All devices are on `192.168.55.0/24` (through a switch):

| Device | IP |
|---|---|
| IV3 camera | `192.168.55.192` |
| Ubuntu PC (FTP receiver) | `192.168.55.20` |
| UR robot | `192.168.55.206` (set in `config.json`) |

The IV3 is configured once in IV3-Navigator on Windows, and the settings stay on the camera.
Use FTP to `192.168.55.20:2121`, user `iv3` / password `iv3pass`, passive mode, **all** images, JPEG,
and an internal trigger. See `HANDOFF_windows.md` for step-by-step instructions and troubleshooting.

## 4. Robot setup (teach pendant, once)

- **e-Series:** enable Remote Control and switch the pendant to *Remote*. Enable RTDE and Dashboard
  (Settings > Security > Services).
- Set the **TCP** and the **payload** (camera + mount).
- First runs: speed slider at ~25%, a hand on the e-stop, and the area clear.

## 5. Run order

```bash
python run_camera.py --receive-only   # terminal 1: receives IV3 images into incoming/
python robot.py                       # terminal 2: prints the pose, which means the connection is OK
python workspace.py                   # once: hand-guide the arm around its allowed space
python home.py                        # once: save HOME and calibrate (again if the camera moves)
python go_to.py "water bottle" --dry-run    # check last_target.jpg, no motion
python measure.py "water bottle" --material metal
python chat.py                        # or drive everything in plain English
```

Every motion asks for confirmation and is checked against `workspace.json`.

## Notes

- `home.json` and `workspace.json` are specific to one robot, camera mount, and table, so redo them on a new setup.
- The gripper is a **dummy**: `gripper.py` only logs the planned width, force, and torque to `gripper_log.jsonl`.
- Next step: record demonstrations with LeRobot and fine-tune `lerobot/smolvla_base` (SmolVLA).
  This pipeline can produce those demonstrations.
