# All-sensor recorder (T10 / T14)

Records everything the A2's body reports, one folder per session, so each activity (lying, standing, walking, turning) has its joints, IMUs, feet, UWB, camera frames and an optional LiDAR clip together. It **only reads**: it never sends a command to the robot.

| File | What it is |
|---|---|
| `sensor_recorder.py` | **The recorder.** One CSV per sensor stream, plus `summary.txt` |
| `camera_snap.py` | Front-camera JPEG snapshots (default 1 per second) into `camera/` |
| `record_session.sh` | One command on PC2: recorder + optional camera + optional LiDAR clip |
| `plot_session.py` | `overview.png` for a session: motor power, motor temperature, foot forces, speed |
| `fake_sensors.py` | Pretend robot for laptop tests: same topics, types and rates |

## What it records

| CSV | From | Saved at | Columns |
|---|---|---|---|
| `joints.csv` | `/lowstate` (unitree_hg, ~1050 Hz) | 50 rows/s | per motor `m0..m11`: angle `q` (rad), speed `dq` (rad/s), torque `tau` (Nm), temperature, mode; `mech_w` = Σ tau × dq |
| `imu.csv` | `/lowstate` imu_state | 50 rows/s | quaternion (w first), gyro, acceleration, roll/pitch/yaw, temperature |
| `sport.csv` | `/lf/sportmodestate` (20 Hz) | every message | mode, gait, position, velocity, body height, foot forces, foot positions and speeds, obstacle ranges |
| `imu2.csv` | `/lf/secondary_imu` | 50 rows/s | same as `imu.csv`. **Empty on our robot**: the topic is advertised but sends nothing (29 Oct) |
| `lidar_imu_a/b.csv` | `/lidar_a/imu`, `/lidar_b/imu` (~200 Hz) | 50 rows/s | only while the Hesai driver runs |
| `uwb.csv` | `/uwbstate` (2 Hz) | every message | UWB tag estimates, joystick |
| `camera/` | front camera | `--camera` fps | JPEGs + `camera_index.csv` |
| `lidar_bag/` | `/lidar_a/points`, `/lidar_b/points` | full rate | rosbag, only with `--lidar` |

Every CSV starts with `time_iso` (wall clock) and `t_s` (seconds since start), the same clock as the battery logger, so the files can be joined.

**Motor order:** `m0..m11` are probably FR, FL, RR, RL × (hip, thigh, calf), like the Go2. This is inferred, not confirmed, so the columns are not named by leg.

**Not recorded:** the battery (run the battery logger alongside, as usual); microphone audio (people's voices); GNSS (it's on the Jetson, and no fix has been read yet).

## Size and CPU

- A 2-minute session without camera or LiDAR is about **5 MB** of CSV (about 1.5–2 MB gzipped; laptop test: 15 s = 650 KB), small enough for GitHub.
- Camera at 1 fps: about 15–25 MB per 2 minutes.
- **LiDAR clouds: about 3.4 GB per minute** for both LiDARs. Keep `--lidar` to about 10 s, and don't put them on GitHub (100 MB file limit). Use a Drive link instead.
- CPU (4 Nov 2026 change): messages are now unpacked only when a row is saved (`raw=True` subscriptions). Laptop fake-robot test: **59 % → 36 %** of one core, same rows and same CSV columns. `--decode-all` = the old way, for comparison. What is left is Python waking up for every message (~1300/s), mostly `/lowstate`. On PC2 with the LiDAR stack running: **94 % (old, 2 Nov) → 52 % (new, 4 Nov)**; 40 % without the LiDAR IMUs. If PC2 is busy, try `--lowstate-topic /lf/lowstate` (its rate is not measured yet).

## Test on the laptop (no robot)

Terminal 1:

```bash
a2local
```

```bash
python3 ~/unitree_a2/recorder/fake_sensors.py --lidar
```

Terminal 2:

```bash
a2local
```

```bash
python3 ~/unitree_a2/recorder/sensor_recorder.py --label test --duration 15
```

✅ The summary lists all 7 streams with 0 gaps. Tested 29 Oct 2026: joints 1000 Hz in → 49 rows/s saved.

## Put it on PC2 (once)

```bash
scp -r ~/unitree_a2/recorder a2-pc2:~/a2_recorder
```

It goes in our own folder `~/a2_recorder`, and uses the ROS environment and messages from `~/a2_battery` and the SDK copy in `~/a2_wireless`. Nothing is installed system-wide.

## Record a session on PC2

```bash
ssh -t a2-pc2
```

```bash
bash ~/a2_recorder/record_session.sh lying 120
```

With camera snapshots and a 10 s LiDAR clip (the LiDAR driver must be running):

```bash
bash ~/a2_recorder/record_session.sh walking 120 --camera 1 --lidar 10
```

✅ Ends with `[session] done:` and the folder size. Look at `summary.txt`: streams with 0 messages are listed at the bottom.

Then copy the session to the laptop and plot it:

```bash
scp -r a2-pc2:~/a2_recorder/sessions ~/unitree_a2/recorder/
```

```bash
python3 ~/unitree_a2/recorder/plot_session.py ~/unitree_a2/recorder/sessions/<session folder>
```

## Before sharing a session

- Camera frames can show people and the site. Check them before uploading anywhere shared.
- Gzip the CSVs (`gzip -k *.csv`) before adding them to GitHub.
