# Handoff: configure Keyence IV3 from Windows (IV3-Navigator)

I'm a beginner. Explain each step in plain words. Help me configure my Keyence IV3 vision
sensor in IV3-Navigator on this Windows laptop so it uploads every image by FTP to my
Ubuntu laptop. The Ubuntu side is already done and tested.

## The overall project
- Keyence IV3 camera, mounted on a UR5 arm. Ignore arm motion for now.
- Ubuntu laptop runs `~/keyence_vla/run_camera.py`: an FTP server that receives each IV3
  image and runs SmolVLM2 (the vision-language model inside SmolVLA) to identify table
  objects (bottles, cans, PCBs, household items). Results go to `results/*.json`.
- IV3-Navigator is Windows-only. Its settings are stored on the camera, so after setup
  the camera uploads to Ubuntu without Windows.

## Network (no router, no switch: ONE Ethernet cable, moved between laptops)
| Device | IP | Mask |
|---|---|---|
| IV3 camera | 192.168.55.192 | 255.255.255.0 |
| Ubuntu laptop (FTP server, receiver running) | 192.168.55.20 | 255.255.255.0 |
| Windows laptop (this one) | set to 192.168.55.30 | 255.255.255.0, no gateway |

My old notes said the laptop was 192.168.54.150. That's wrong: it's a different subnet
from the camera. Don't use 54.x anywhere.

## Already verified on Ubuntu
- Ubuntu pings the camera at 192.168.55.192 (about 0.3 ms).
- Ubuntu firewall (ufw) is disabled, so nothing blocks port 2121.
- FTP receiver is listening on 0.0.0.0:2121, user `iv3`, password `iv3pass`, passive
  ports 60000-60099. A local test upload worked and produced a result JSON.
- PROBLEM: the camera has never tried to connect to the receiver (zero FTP sessions
  logged), even though the camera's FTP target was set to 192.168.55.20 port 2121.
  So the remaining issue is almost certainly a camera setting.

## What I need from Claude on Windows
1. Set the Windows Ethernet adapter to 192.168.55.30 / 255.255.255.0
   (Win+R, `ncpa.cpl`, Ethernet, Properties, IPv4), or tell me the exact steps.
   Then `ping 192.168.55.192`.
2. Guide me through IV3-Navigator to confirm or fix:
   - Image output / FTP transfer is ENABLED (may be a separate on/off switch from the
     server details).
   - FTP server IP 192.168.55.20, port 2121, user iv3, password iv3pass, passive mode ON.
   - Transfer condition: ALL (not NG only). Format: JPEG (or BMP, NOT iv3p).
   - Trigger: INTERNAL, about 1000 ms interval, so it captures continuously.
   - A program/inspection exists (any simple tool is fine; only the images matter).
   - Settings are SAVED/TRANSFERRED to the sensor, not just edited in Navigator.
   - Sensor is in RUN mode (not setup mode). Disconnect Navigator afterwards.
3. Don't trust the FTP "connection test" button while the cable is in Windows: Ubuntu
   isn't reachable then, so it will fail. That's expected.
4. Then I move the cable to the Ubuntu laptop. The camera should start uploading within
   seconds.

## If it still doesn't upload after moving the cable
On Ubuntu, run: `sudo timeout 30 tcpdump -ni enp129s0 host 192.168.55.192 and not icmp`
- No packets: the camera isn't sending. Re-check enable / trigger / Run mode / saved.
- Packets to another IP or port: the target setting wasn't saved.
- Packets to :2121 that fail: login or passive-mode issue on the Ubuntu side.

Help me find the right menus. Ask me for screenshots of IV3-Navigator pages whenever
it would help. Menu names vary by firmware; look for "FTP", "Image output",
"Image transfer", "Output destination", "Trigger".
