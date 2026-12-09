# Simulator

This folder holds what is needed to make the simulated cave run of the report again. The run is made in SimEnvGoDot, the Godot simulator of the group. SimEnvGoDot itself is not included.

## Folders

| Folder | Content |
|---|---|
| `scene/` | The scene that was run. Copy it to `SimEnvGoDot/Tests/Cave Hall/` |
| `godot_patches/` | Two changes to the underwater optics of SimEnvGoDot |
| `scripts/` | The Python scripts that made the scene, and the script that makes the IMU |

### scene

| File | Content |
|---|---|
| `cave_hall_textured_2laps.tscn` | The scene: cave, vehicle, sensors and the route of two laps |
| `keypoints_cave_2laps.txt` | The route. Time, position and attitude of each key point of the spline that the vehicle follows |
| `turbidity_zones.gd` | Turns the water turbid inside the zones along the route and logs `turbidity.csv` |
| `cave_meta.json` | The geometry of the cave, the route and the turbid zones |
| `data/` | Not included here. The meshes and textures of the cave are in `SimEnvGoDot/Tests/Cave Hall/data/` in the project folder. The scene uses `rock.bin`, `tunnel_rest.bin`, `smooth.bin`, `objects.bin`, `rock.png` and `mud.png` |

### godot_patches

| File | What it changes |
|---|---|
| `turbid_patch.py` | Adds backscatter of the vehicle's own lamps in turbid water |
| `no_sunlight_patch.py` | Lets a scene turn the sunlight off, so only the lamps light the cave |

Both are opt-in. Scenes that do not ask for them are not changed.

### scripts

| File | What it does |
|---|---|
| `make_hall.py` | Builds the cave mesh and the base scene `cave_hall.tscn` |
| `hall_geometry.py`, `cave_geometry.py`, `network_geometry.py` | The cave as an implicit surface, meshed with marching cubes, and the objects in it |
| `make_cave.py`, `make_network.py`, `scene_patch.py` | Functions for the scene that `make_hall.py` uses: sensors, lamps, route and the profiling sonar for SVIn2 |
| `split_smooth_texture.py` | Splits the mesh of the main tunnel so that the smooth stretch can get the rock texture |
| `make_hall_scenario.py` | Writes the final scene from the base scene: turbid zones, two laps and the FLS settings |
| `godot_spline.py` | The pose spline of Godot in Python, so the true motion is known exactly |
| `synth_imu.py` | Makes the IMU log from the true motion and a noise model, one log per seed |
| `scenes.py` | Finds the scene files from a run folder |

The scripts are kept as they were run, so that the scene can be made again exactly. They were also used for other caves during the project, and their comments still name these.

## Making the run

1. Apply the two patches to SimEnvGoDot and let Godot import the project.

        python3 godot_patches/turbid_patch.py <SimEnvGoDot>
        python3 godot_patches/no_sunlight_patch.py <SimEnvGoDot>
        godot --headless --path <SimEnvGoDot> --import

2. Copy `scene/` to `<SimEnvGoDot>/Tests/Cave Hall/`. The scene can also be built from the scripts. This needs numpy, scipy, scikit-image and opencv-python.

        python3 scripts/make_hall.py --out "<SimEnvGoDot>/Tests/Cave Hall"
        python3 scripts/split_smooth_texture.py <SimEnvGoDot>
        python3 scripts/make_hall_scenario.py <SimEnvGoDot> --name Cave_Hall_textured_2laps --fls-speckle 0.6 --laps 2 \
            --no-zone smooth --textured-smooth --fls-range 9 --fls-bins 608

3. Run the scene. It takes 1436 s of simulated time.

        godot --path <SimEnvGoDot> 'res://Tests/Cave Hall/cave_hall_textured_2laps.tscn' --fixed-fps 60 --quit-after 86340

   The logs are written to `SimulationOutput/Cave_Hall_textured_2laps/`. This is the run folder that MMCN, ORB-SLAM3 and SVIn2 read.

4. Make the IMU logs. Seed 0 is written to the run folder, and seeds 1 to 9 to its folder `seeds/`.

        python3 scripts/synth_imu.py <run folder> --keypoints scene/keypoints_cave_2laps.txt
        for k in 1 2 3 4 5 6 7 8 9; do
          python3 scripts/synth_imu.py <run folder> --keypoints scene/keypoints_cave_2laps.txt --seed $k \
              --out <run folder>/seeds/imu_s$k.csv
        done

## The run folder

| File | Used by |
|---|---|
| `camera/`, `camera_right/` | The stereo images. ORB-SLAM3 and SVIn2 |
| `FLS images/` | The FLS images and their time stamps. MMCN |
| `pressure.csv` | The pressure sensor. MMCN |
| `ground_truth_at_pressure.csv` | The true pose of the pressure sensor. Evaluation, and the simulated AHRS of MMCN |
| `imu.csv`, `seeds/imu_s<k>.csv` | The IMU of each seed, from `synth_imu.py`. All methods |
| `msis_profiling.csv` | The profiling sonar. SVIn2 with sonar |
| `turbidity.csv` | How turbid the water is at each time |

The scene also logs a DVL (`dvl.csv`) and a mechanically scanned sonar (`msis.csv`). They are not used in the report.
