# A stereo rig from calibration to millimetres, and what drift does to it

Two cameras about 100 mm apart. I calibrated them, rectified the pictures and turned the result into a
depth measurement. Then I looked at three questions and answered each with numbers: how the depth error
grows with distance, what a calibration error that small does to it, and how to find and undo a camera
that has moved by a few hundredths of a degree since it was calibrated.

I did it the same way as in [calib-from-scratch](https://github.com/Prashant-Bhar8waj/camera_calibration). The pictures are rendered
through cameras whose true numbers are known, so I can measure every error against the truth. OpenCV
finds the corners.

![The same board before and after rectification](docs/figures/rectified.jpg)

## What came out

1. The calibration is accurate where it matters, even though one of its numbers is not. Over 20
   calibrations the baseline is right to 0.04 mm (one std), and the depth agrees with the true rig to
   well under a millimetre. The rotation between the cameras is off by 0.05 degrees about the vertical
   axis. On its own that would move depths at 1 m by about 8 mm. But an error in the direction of the
   baseline offsets it, so the two together still give the right depths in the range that was
   calibrated.
2. The random depth error grows with the square of the distance, as Z² / (f B) predicts. The spread over
   the board's corners goes from 0.45 mm at 400 mm to 4.5 mm at 1500 mm. That fits a disparity noise of
   0.15 px.
3. A rotation error of 0.02 degrees costs 8 mm at 1.5 m, and a stage fit removes it. The measured error
   matches the prediction Z² / (f B) x f θ. I fitted Z = a / (d - d0) at stops from 400 to 900 mm, and
   this absorbs the error completely, also beyond the fitted range. The reason is that this error is a
   pure disparity offset, which is exactly the case the formula describes.
4. The usual check after rectification cannot see the drift that hurts depth most. If camera 2 turns
   about the vertical axis by 0.05 degrees, depths at 1 m move by 9 mm, but the row difference stays at
   its noise level of 0.15 px. A tilt of the same size about the horizontal axis does the opposite: rows
   move by 0.7 px and depth does not change at all.
5. Refitting from point matches is not enough. A few pictures of the board are. With 300 matched points
   and 0.1 px of noise, the turn comes out with an error of about 0.01 degrees, and the depth at 1 m is
   about 2 mm off, whatever the drift was. For the drifts that did not affect depth, that is worse than
   no fix. One board pair brings the depth error down to 0.15 mm, three bring it under 0.1 mm.
6. Even the true rig reads 1 to 3 mm short at 1 to 1.5 m. This comes from corner finding. On the far
   board a square is 8 pixels wide, and OpenCV's corners there are biased by up to 0.17 px, by a
   different amount in each camera. The disparity bias that results is 0.1 px, and it accounts for the
   whole error.

![Random and systematic depth error](docs/figures/stage.png)

![What each drift does](docs/figures/drift.png)

![What each fix leaves](docs/figures/fixes.png)

## Numbers

### Calibration, 20 repeats

I calibrated each camera from 20 tilted pictures of a 9 x 6 board with 25 mm squares. R and T then come
from 12 pictures that both cameras see, with the intrinsics held fixed.

| | Median | Worst of 20 |
|---|---|---|
| baseline error | 0.03 mm | 0.10 mm |
| rotation error about x / y / z | 0.023 / 0.046 / 0.001 degrees | 0.07 / 0.16 / 0.006 degrees |
| reprojection error (RMS) | 0.064 px | |

### Depth on the stage

The board here has 15 mm squares. It faces the cameras, centred between them, and sits at 12 stops from
400 to 1500 mm. The values are medians over 20 repeats.

| Distance | Spread over corners | Mean error, true rig | Mean error, rig 0.02 degrees off |
|---|---|---|---|
| 400 mm | 0.45 mm | -0.1 mm | -0.7 mm |
| 1000 mm | 1.5 mm | -1.7 mm | -5.1 mm |
| 1500 mm | 4.5 mm | -3.1 mm | -10.9 mm |

### Drift of camera 2 by 0.05 degrees, 10 repeats

| Turn about | Row difference | Depth error at 1 m | After matches (0.5 to 2.5 m) | After 1 board pair | After 8 board pairs |
|---|---|---|---|---|---|
| x (tilt) | 0.74 px | 0.00 mm | 2.1 mm | 0.14 mm | 0.04 mm |
| y (turn in or out) | 0.15 px | 9.2 mm | 1.7 mm | 0.16 mm | 0.06 mm |
| z (roll) | 0.20 px | 0.14 mm | 1.9 mm | 0.11 mm | 0.05 mm |

Without any drift the row difference is 0.14 px. That comes from the 0.1 px noise on each matched point.

## Things to keep in mind

- I modelled the drift as camera 2 turning about its own centre. A real mount can also shift, and focus
  or temperature can change the intrinsics. I did not simulate any of that.
- The matched points for the drift experiment are generated directly, with Gaussian noise of 0.1 px and
  no false matches. A real feature matcher gives outliers and needs a robust fit.
- I measured separately why the fix from matches is weak. Without noise it is exact. With 0.1 px noise
  and 300 points, the turn about y scatters by 0.014 degrees, against 0.0005 for the turn about x. Ten
  times more points reduce this about threefold.
- The depth errors after each fix are measured on noise-free points of a wall at 1 m. So they show the
  error of the calibration alone.
- The stage is ideal: its axis is the camera axis and its zero is known. Note 13 of my calibration notes
  lists what goes wrong on a real one, and none of it is simulated here.
- All numbers come from one run of the script with fixed seeds. Inside that run the calibration and the stage are repeated 20 times and each drift case 10 times. Each repeat has new poses and new noise.

## How it works

- [src/stereorig/stereo.py](src/stereorig/stereo.py) has the rig, the calibration of R and T with
  Levenberg-Marquardt, triangulation by the midpoint of the two rays, and rectification. For
  rectification the new x axis lies along the baseline, and both virtual cameras get the same focal
  length.
- [src/stereorig/drift.py](src/stereorig/drift.py) has the two fixes. From matches, the turn is fitted to
  the Sampson distance of each match to its epipolar line. From the board, it is fitted to the
  reprojection error of the corners in both cameras.
- `camera.py`, `zhang.py`, `refine.py`, `detect.py` and `synth.py` are copied from calib-from-scratch.
- [scripts/01_experiments.py](scripts/01_experiments.py) runs everything, in parallel processes.

## Run it

```bash
pip install -e . pytest
pytest                                  # 7 tests
WORKERS=20 python scripts/01_experiments.py   # about 2 minutes with 25 processes on a Linux server
python scripts/02_figures.py
```

I tested it with Python 3.13 and 3.14, NumPy 2.5 and OpenCV 5.1.

## What is not here

- No dense matching. Depth comes from board corners, which are found to a fraction of a pixel. Dense
  matching on real surfaces is less precise.
- No real cameras.
- No temperature model, no shift of a camera, no change of focus.
- No comparison with OpenCV's `stereoCalibrate` and `stereoRectify`.
