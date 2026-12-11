# Archived real-scene experiments

These documents describe a real-scene (NuRec Gaussian appearance + LiDAR-derived
collision) validation path that this repository no longer ships.

The runtime for it was removed: the `move_real_scene_lab` task, its env configs,
`isaaclab_twist2_g1/real_scenes/`, `isaaclab_twist2_g1/tools/real_scene/`, and the
`assets/objects/real_scene/` payload cache are all gone. Commands in these files
therefore do not run against the current tree.

They are kept only as a record of the measurements and design decisions. For the
supported tasks and scenes, see [the main documentation index](../../../README.md)
and [isaaclab_twist2_g1/README.md](../../../isaaclab_twist2_g1/README.md).

| File | Content |
| --- | --- |
| `REAL2SIM_GAUSSIAN_SCENE_GUIDE.md` | Building and deploying a Gaussian real-scene asset |
| `ODIN1_COLMAP_INDEPENDENT_REPAIRED_3DGRUT_30K_LIDAR_COLLISION.md` | Odin scene reconstruction and collision repair report |
| `ODIN1_COLMAP_INDEPENDENT_REPAIRED_3DGRUT_30K_LIDAR_COLLISION_ZH.md` | Chinese version of the above |
| `real_scene_ab_validation_20260718.md` | A/B validation of the repaired scene |
| `real_scene_collision_repair_visual_report_20260718.md` | Visual report of the collision repair |
| `real_scene_multi_seed_stitch_prior5_20260718.md` | Multi-seed stitch trial |
| `real_scene_overhead_clearance_trial_20260718.md` | Overhead clearance trial |
| `real_scene_region_guided_optimization_20260718.md` | Region-guided optimization |
| `real_scene_repair_rule_review_20260718.md` | Repair rule review |
