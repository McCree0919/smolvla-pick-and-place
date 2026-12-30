# Pick and place in 78 seconds

[![Play the SmolVLA demo](../media/demo-poster.jpg)](https://mccree0919.github.io/smolvla-pick-and-place/)

[Watch or download the video](https://mccree0919.github.io/smolvla-pick-and-place/) · [Trial IDs and trace hashes](clips.json) · [Experiment tables](../../evidence/README.md) · [Project overview](../../README.md)

The silent film uses English captions and MuJoCo replays of 13 selected trials. In each split screen the left and right controllers start from the same state with the same policy checkpoint. The captions report the full test counts for the indicated object or panel. Each shot illustrates a mechanism and is only one example.

| Start | What to watch |
| --- | --- |
| 00:00 | A bottle moves to the basket. The moving camera is for presentation only. |
| 00:07.5 | The fixed and wrist cameras show the same cereal box trial. Hand height comes from the saved robot state. |
| 00:15.5 | The original gripper closes above the lemon. A lower target changes the outcome. |
| 00:25 | A direct approach tips the box. An overhead approach leaves it upright for the grasp. |
| 00:34.5 | At half speed, the gripper stalls over the basket. The right controller raises the vertical target by 48 mm. |
| 00:44.5 | A different box remains upright after opening. The episode reaches its time limit without a positive signal. |
| 00:51.5 | In the regression trial the original grasp loses the bread in transit. The correction changes the grasp depth from 28 to 52 mm. |
| 01:01.5 | The wrist views revisit the same trial at two-thirds speed. The comparison table uses the separate 128-case bread study. |
| 01:08.5 | The final controller succeeds in 628 of 640 transfer trials. Native and delayed-close results appear separately. |

## Where the footage comes from

[Capture](capture.py) feeds archived commands back into the original simulator worker. It verifies the run lock, audit record, case and trajectory digests, then checks robot state at every step, reward and termination after each command, and both RGB observations at every recorded policy query. The 13 replays cover 2,679 commands, 2,692 states including resets, and 120 queries. Some original comparisons reuse an identical action trace under the [experiment rules](../../evidence/README.md).

The camera views are rendered again at higher resolution. The opening orbit, close crops and labels are presentation choices. The policy receives only its original inputs. A completed trial holds its last image while the other side continues. Some failure excerpts stop early and display the final recorded outcome. Success means the simulator first reported the object in the basket. It ends the episode immediately.

## Check the clip selection

Run from the repository root with standard Python 3.10 or later.

```sh
python -B docs/demo/verify.py
```

This checks case IDs, outcomes, lengths and matched starts against the portable records. With the original archive, add `--archive .` to verify the audit files, markers and trajectory hashes. The checker reads metadata. It does not compare encoded video pixels.

The released MP4 has 1,560 frames at 20 fps, 1600 × 900 pixels, H.264 video and no audio stream. Its SHA-256 digest is `097e8bac2fe55c1c44e8870a1b2af32fc89247fd8e79db852a068911e748801b`.

## Rebuild from the original experiment archive

The following PowerShell commands require the simulator environment, asset versions, verified start banks and original `runs/stage8` through `runs/stage10` directories. A source checkout alone supports the checks above. Run each capture in a separate interpreter to isolate the worker for that stage. Leave Python assertions enabled.

```powershell
python -B docs/demo/verify.py --archive .
.\sim\.venv\Scripts\python.exe -B -u docs\demo\capture.py --out runs\film\frames --stage 8
.\sim\.venv\Scripts\python.exe -B -u docs\demo\capture.py --out runs\film\frames --stage 9
.\sim\.venv\Scripts\python.exe -B -u docs\demo\capture.py --out runs\film\frames --stage 10
python -B docs\demo\render.py --frames runs\film\frames --out runs\film\media
```

[The compositor](render.py) uses NumPy, Pillow, imageio-ffmpeg with libx264, and the local Segoe UI and Consolas fonts. The default font directory is the Windows system font folder. Use `--fonts PATH` to locate those files elsewhere or `--preview` to render review stills. Re-encoding with other fonts, graphics drivers or encoder versions can change the file digest.
