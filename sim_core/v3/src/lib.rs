pub mod action_90v2;
pub mod arena_group;
pub mod match_sim;
pub mod obs_entity;
pub mod rewards;
pub mod setters;
pub mod snapshot;

#[cfg(feature = "python")]
mod py_bindings {
    use std::sync::OnceLock;

    use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
    use pyo3::intern;
    use pyo3::prelude::*;
    use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

    use crate::action_90v2::{Action90V2, NUM_ACTIONS_90V2};
    use crate::arena_group::{
        GroupBufferPointers, SimConfig, SimGroup, init_rocketsim as rust_init_rocketsim,
    };
    use crate::match_sim::MatchSim;
    use crate::obs_entity::{ENTITY_COUNT, ENTITY_DIM, build_entity_obs_from_snapshot};
    use crate::rewards::{
        RewardConfig, TERMINAL_NORMAL, TERMINAL_NOT_TERMINAL, TERMINAL_TRUNCATED,
    };
    use crate::setters::{SETTER_KICKOFF, SETTER_PROCEDURAL, SETTER_SNAPSHOT};
    use crate::snapshot::{
        ArenaSnapshot, BoostPadSymmetry, MAX_CARS, Mat3Pod, NUM_BOOST_PADS, SNAPSHOT_BYTES,
        Vec3Pod, mirror_snapshot_left_right, rotator_to_rotmat,
        swap_snapshot_teams as rust_swap_snapshot_teams,
    };

    fn map_err(msg: String) -> PyErr {
        if msg.contains("out of range") {
            PyIndexError::new_err(msg)
        } else if msg.contains("expects")
            || msg.contains("mismatch")
            || msg.contains("must be")
            || msg.contains("must satisfy")
            || msg.contains("finite")
            || msg.contains("sum to")
            || msg.contains("null pointer")
        {
            PyValueError::new_err(msg)
        } else {
            PyRuntimeError::new_err(msg)
        }
    }

    #[pyclass(name = "RewardConfig", module = "sim_core._sim_core_v3", from_py_object)]
    #[derive(Clone)]
    struct PyRewardConfig {
        #[pyo3(get, set)]
        goal_weight: f32,
        #[pyo3(get, set)]
        first_touch_weight: f32,
        #[pyo3(get, set)]
        touch_weight: f32,
        #[pyo3(get, set)]
        target_distance_weight: f32,
        #[pyo3(get, set)]
        ball_progress_weight: f32,
        #[pyo3(get, set)]
        vel_to_ball_weight: f32,
        #[pyo3(get, set)]
        vel_ball_to_goal_weight: f32,
        #[pyo3(get, set)]
        face_ball_weight: f32,
        #[pyo3(get, set)]
        touch_accel_weight: f32,
        #[pyo3(get, set)]
        aerial_touch_weight: f32,
        #[pyo3(get, set)]
        boost_pickup_weight: f32,
        #[pyo3(get, set)]
        normalization_distance: f32,
        #[pyo3(get, set)]
        potential_gamma: f32,
    }

    impl From<&PyRewardConfig> for RewardConfig {
        fn from(v: &PyRewardConfig) -> Self {
            Self {
                goal_weight: v.goal_weight,
                first_touch_weight: v.first_touch_weight,
                touch_weight: v.touch_weight,
                target_distance_weight: v.target_distance_weight,
                ball_progress_weight: v.ball_progress_weight,
                vel_to_ball_weight: v.vel_to_ball_weight,
                vel_ball_to_goal_weight: v.vel_ball_to_goal_weight,
                face_ball_weight: v.face_ball_weight,
                touch_accel_weight: v.touch_accel_weight,
                aerial_touch_weight: v.aerial_touch_weight,
                boost_pickup_weight: v.boost_pickup_weight,
                normalization_distance: v.normalization_distance,
                potential_gamma: v.potential_gamma,
            }
        }
    }

    impl From<RewardConfig> for PyRewardConfig {
        fn from(v: RewardConfig) -> Self {
            Self {
                goal_weight: v.goal_weight,
                first_touch_weight: v.first_touch_weight,
                touch_weight: v.touch_weight,
                target_distance_weight: v.target_distance_weight,
                ball_progress_weight: v.ball_progress_weight,
                vel_to_ball_weight: v.vel_to_ball_weight,
                vel_ball_to_goal_weight: v.vel_ball_to_goal_weight,
                face_ball_weight: v.face_ball_weight,
                touch_accel_weight: v.touch_accel_weight,
                aerial_touch_weight: v.aerial_touch_weight,
                boost_pickup_weight: v.boost_pickup_weight,
                normalization_distance: v.normalization_distance,
                potential_gamma: v.potential_gamma,
            }
        }
    }

    #[pymethods]
    impl PyRewardConfig {
        #[new]
        fn new() -> Self {
            RewardConfig::default().into()
        }
    }

    #[pyclass(name = "SimConfig", module = "sim_core._sim_core_v3")]
    struct PySimConfig {
        #[pyo3(get, set)]
        num_arenas: usize,
        #[pyo3(get, set)]
        team_size: usize,
        #[pyo3(get, set)]
        blue_team_size: usize,
        #[pyo3(get, set)]
        orange_team_size: usize,
        #[pyo3(get, set)]
        num_threads: usize,
        #[pyo3(get, set)]
        tick_skip: usize,
        #[pyo3(get, set)]
        action_delay: usize,
        #[pyo3(get, set)]
        no_touch_seconds: f32,
        #[pyo3(get, set)]
        max_episode_seconds: f32,
        #[pyo3(get, set)]
        subgame_max_episode_seconds: f32,
        #[pyo3(get, set)]
        reward: Py<PyRewardConfig>,
        #[pyo3(get, set)]
        collision_meshes_dir: String,
        #[pyo3(get, set)]
        pin_threads: bool,
        #[pyo3(get, set)]
        thread_affinity_offset: usize,
        #[pyo3(get, set)]
        light_mem_weight: bool,
        #[pyo3(get, set)]
        use_direct_controls: bool,
    }

    #[pymethods]
    impl PySimConfig {
        #[new]
        fn new(py: Python<'_>) -> PyResult<Self> {
            let d = SimConfig::default();
            let reward = Py::new(py, PyRewardConfig::from(d.reward))?;
            Ok(Self {
                num_arenas: d.num_arenas,
                team_size: d.team_size,
                blue_team_size: d.blue_team_size,
                orange_team_size: d.orange_team_size,
                num_threads: d.num_threads,
                tick_skip: d.tick_skip,
                action_delay: d.action_delay,
                no_touch_seconds: d.no_touch_seconds,
                max_episode_seconds: d.max_episode_seconds,
                subgame_max_episode_seconds: d.subgame_max_episode_seconds,
                reward,
                collision_meshes_dir: d.collision_meshes_dir,
                pin_threads: d.pin_threads,
                thread_affinity_offset: d.thread_affinity_offset,
                light_mem_weight: d.light_mem_weight,
                use_direct_controls: d.use_direct_controls,
            })
        }
    }

    #[pyclass(name = "GroupBufferPointers", module = "sim_core._sim_core_v3")]
    #[derive(Clone, Copy, Default)]
    struct PyGroupBufferPointers {
        inner: GroupBufferPointers,
    }

    #[pymethods]
    impl PyGroupBufferPointers {
        #[new]
        fn new() -> Self {
            Self::default()
        }

        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (
            entities,
            entity_mask,
            action_mask,
            actions,
            rewards,
            terminals,
            boot_indices,
            boot_entities,
            boot_entity_mask,
            controls = 0,
            setter_modes = 0
        ))]
        fn set_ptrs(
            &mut self,
            entities: usize,
            entity_mask: usize,
            action_mask: usize,
            actions: usize,
            rewards: usize,
            terminals: usize,
            boot_indices: usize,
            boot_entities: usize,
            boot_entity_mask: usize,
            controls: usize,
            setter_modes: usize,
        ) {
            self.inner.set_ptrs(
                entities,
                entity_mask,
                action_mask,
                actions,
                rewards,
                terminals,
                boot_indices,
                boot_entities,
                boot_entity_mask,
                controls,
                setter_modes,
            );
        }
    }

    #[pyclass(name = "ArenaSnapshot", module = "sim_core._sim_core_v3", from_py_object)]
    #[derive(Clone, Copy)]
    struct PyArenaSnapshot {
        inner: ArenaSnapshot,
    }

    #[pymethods]
    impl PyArenaSnapshot {
        #[new]
        fn new() -> Self {
            Self {
                inner: ArenaSnapshot::default(),
            }
        }

        #[getter]
        fn version(&self) -> u32 {
            self.inner.version
        }

        #[getter]
        fn num_blue(&self) -> u8 {
            self.inner.num_blue
        }

        #[getter]
        fn num_orange(&self) -> u8 {
            self.inner.num_orange
        }

        #[getter]
        fn tick_count(&self) -> u64 {
            self.inner.tick_count
        }

        fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
            let buf = self.inner.to_bytes();
            PyBytes::new(py, &buf)
        }

        #[staticmethod]
        fn from_bytes(b: &Bound<'_, PyBytes>) -> PyResult<Self> {
            let snap = ArenaSnapshot::from_bytes(b.as_bytes()).map_err(PyValueError::new_err)?;
            Ok(Self { inner: snap })
        }
    }

    #[pyclass(name = "SimGroup", module = "sim_core._sim_core_v3")]
    struct PySimGroup {
        inner: SimGroup,
        pad_pos_tuples: OnceLock<[Py<PyTuple>; NUM_BOOST_PADS]>,
    }

    #[pymethods]
    impl PySimGroup {
        #[new]
        #[pyo3(signature = (config, base_seed = 1))]
        fn new(py: Python<'_>, config: &PySimConfig, base_seed: u64) -> PyResult<Self> {
            let reward_cfg = RewardConfig::from(&*config.reward.borrow(py));
            let rust_cfg = SimConfig {
                num_arenas: config.num_arenas,
                team_size: config.team_size,
                blue_team_size: config.blue_team_size,
                orange_team_size: config.orange_team_size,
                num_threads: config.num_threads,
                tick_skip: config.tick_skip,
                action_delay: config.action_delay,
                no_touch_seconds: config.no_touch_seconds,
                max_episode_seconds: config.max_episode_seconds,
                subgame_max_episode_seconds: config.subgame_max_episode_seconds,
                reward: reward_cfg,
                collision_meshes_dir: config.collision_meshes_dir.clone(),
                pin_threads: config.pin_threads,
                thread_affinity_offset: config.thread_affinity_offset,
                light_mem_weight: config.light_mem_weight,
                use_direct_controls: config.use_direct_controls,
            };
            let grp = py
                .detach(|| SimGroup::new(rust_cfg, base_seed))
                .map_err(map_err)?;
            Ok(Self {
                inner: grp,
                pad_pos_tuples: OnceLock::new(),
            })
        }

        fn bind_buffers(&mut self, ptrs: &PyGroupBufferPointers) -> PyResult<()> {
            self.inner.bind_buffers(ptrs.inner).map_err(map_err)
        }

        fn reset_all(&mut self, py: Python<'_>) -> PyResult<()> {
            py.detach(|| self.inner.reset_all()).map_err(map_err)
        }

        fn restore_snapshots(
            &mut self,
            py: Python<'_>,
            snapshots: Vec<PyArenaSnapshot>,
        ) -> PyResult<()> {
            let snaps: Vec<ArenaSnapshot> = snapshots.into_iter().map(|s| s.inner).collect();
            py.detach(|| self.inner.restore_snapshots(snaps))
                .map_err(map_err)
        }

        fn step_first_half_async(&mut self, py: Python<'_>) -> PyResult<()> {
            py.detach(|| self.inner.step_first_half_async())
                .map_err(map_err)
        }

        fn step_second_half_async(&mut self, py: Python<'_>) -> PyResult<()> {
            py.detach(|| self.inner.step_second_half_async())
                .map_err(map_err)
        }

        fn sync(&mut self, py: Python<'_>) -> PyResult<usize> {
            py.detach(|| self.inner.sync()).map_err(map_err)
        }

        fn set_setter_weights(&self, weights: Vec<f32>) -> PyResult<()> {
            self.inner.set_setter_weights(&weights).map_err(map_err)
        }

        fn push_snapshots(&self, snapshots: Vec<PyArenaSnapshot>) {
            let snaps = snapshots.into_iter().map(|s| s.inner).collect();
            self.inner.push_snapshots(snaps);
        }

        fn capture_snapshot(&self, arena_idx: usize) -> PyResult<PyArenaSnapshot> {
            let snap = self.inner.capture_snapshot(arena_idx).map_err(map_err)?;
            Ok(PyArenaSnapshot { inner: snap })
        }

        fn fill_raw_states(
            &self,
            py: Python<'_>,
            ball_ptr: usize,
            cars_ptr: usize,
            pads_ptr: usize,
        ) -> PyResult<()> {
            py.detach(|| self.inner.fill_raw_states(ball_ptr, cars_ptr, pads_ptr))
                .map_err(map_err)
        }

        fn get_arena_state<'py>(&self, py: Python<'py>, arena_idx: usize) -> PyResult<Bound<'py, PyDict>> {
            let snap = self.inner.capture_snapshot(arena_idx).map_err(map_err)?;
            let sym = self.inner.pad_symmetry();

            let vec3_tuple = |v: Vec3Pod| (v.x, v.y, v.z);

            let k_pos = intern!(py, "pos");
            let k_vel = intern!(py, "vel");
            let k_ang_vel = intern!(py, "ang_vel");

            let ball = PyDict::new(py);
            ball.set_item(k_pos, vec3_tuple(snap.ball.pos))?;
            ball.set_item(k_vel, vec3_tuple(snap.ball.vel))?;
            ball.set_item(k_ang_vel, vec3_tuple(snap.ball.ang_vel))?;

            let k_team = intern!(py, "team");
            let k_forward = intern!(py, "forward");
            let k_right = intern!(py, "right");
            let k_up = intern!(py, "up");
            let k_boost = intern!(py, "boost");
            let k_is_on_ground = intern!(py, "is_on_ground");
            let k_has_jumped = intern!(py, "has_jumped");
            let k_has_double_jumped = intern!(py, "has_double_jumped");
            let k_has_flipped = intern!(py, "has_flipped");
            let k_is_demoed = intern!(py, "is_demoed");
            let k_demo_respawn_timer = intern!(py, "demo_respawn_timer");
            let k_air_time_since_jump = intern!(py, "air_time_since_jump");
            let k_has_flip_or_jump = intern!(py, "has_flip_or_jump");
            let k_last_controls = intern!(py, "last_controls");

            let n_cars = (usize::from(snap.num_blue) + usize::from(snap.num_orange)).min(MAX_CARS);
            let mut car_dicts = Vec::with_capacity(n_cars);
            for i in 0..n_cars {
                let c = &snap.cars[i];
                let cd = PyDict::new(py);
                cd.set_item(k_team, c.team as i32)?;
                cd.set_item(k_pos, vec3_tuple(c.pos))?;
                cd.set_item(k_vel, vec3_tuple(c.vel))?;
                cd.set_item(k_ang_vel, vec3_tuple(c.ang_vel))?;
                cd.set_item(k_forward, vec3_tuple(c.rot_mat.forward))?;
                cd.set_item(k_right, vec3_tuple(c.rot_mat.right))?;
                cd.set_item(k_up, vec3_tuple(c.rot_mat.up))?;
                cd.set_item(k_boost, c.boost)?;
                cd.set_item(k_is_on_ground, c.is_on_ground != 0)?;
                cd.set_item(k_has_jumped, c.has_jumped != 0)?;
                cd.set_item(k_has_double_jumped, c.has_double_jumped != 0)?;
                cd.set_item(k_has_flipped, c.has_flipped != 0)?;
                cd.set_item(k_is_demoed, c.is_demoed != 0)?;
                cd.set_item(k_demo_respawn_timer, c.demo_respawn_timer)?;
                cd.set_item(k_air_time_since_jump, c.air_time_since_jump)?;
                let has_flip_or_jump = (c.is_on_ground != 0)
                    || (c.has_jumped == 0)
                    || ((c.has_double_jumped == 0)
                        && (c.has_flipped == 0)
                        && c.air_time_since_jump < 1.25);
                cd.set_item(k_has_flip_or_jump, has_flip_or_jump)?;
                cd.set_item(
                    k_last_controls,
                    (
                        c.last_controls.throttle,
                        c.last_controls.steer,
                        c.last_controls.pitch,
                        c.last_controls.yaw,
                        c.last_controls.roll,
                        f32::from(c.last_controls.jump),
                        f32::from(c.last_controls.boost),
                        f32::from(c.last_controls.handbrake),
                    ),
                )?;
                car_dicts.push(cd);
            }
            let cars = PyList::new(py, &car_dicts)?;

            let pad_pos_cache = self.pad_pos_tuples.get_or_init(|| {
                std::array::from_fn(|k| {
                    let p = sym.positions[k];
                    (p.x, p.y, p.z).into_pyobject(py).unwrap().unbind()
                })
            });
            let k_is_big = intern!(py, "is_big");
            let k_is_active = intern!(py, "is_active");
            let k_cooldown = intern!(py, "cooldown");

            let mut pad_dicts = Vec::with_capacity(NUM_BOOST_PADS);
            for k in 0..NUM_BOOST_PADS {
                let pd = PyDict::new(py);
                pd.set_item(k_pos, pad_pos_cache[k].bind(py))?;
                pd.set_item(k_is_big, sym.is_big[k] != 0)?;
                pd.set_item(k_is_active, snap.boost_pads[k].is_active != 0)?;
                pd.set_item(k_cooldown, snap.boost_pads[k].cooldown)?;
                pad_dicts.push(pd);
            }
            let pads = PyList::new(py, &pad_dicts)?;

            let out = PyDict::new(py);
            out.set_item(intern!(py, "tick_count"), snap.tick_count)?;
            out.set_item(intern!(py, "ball"), ball)?;
            out.set_item(intern!(py, "cars"), cars)?;
            out.set_item(intern!(py, "boost_pads"), pads)?;
            Ok(out)
        }

        #[getter]
        fn num_arenas(&self) -> usize {
            self.inner.num_arenas()
        }
        #[getter]
        fn team_size(&self) -> usize {
            self.inner.team_size()
        }
        #[getter]
        fn blue_team_size(&self) -> usize {
            self.inner.blue_team_size()
        }
        #[getter]
        fn orange_team_size(&self) -> usize {
            self.inner.orange_team_size()
        }
        #[getter]
        fn players_per_arena(&self) -> usize {
            self.inner.players_per_arena()
        }
        #[getter]
        fn num_players(&self) -> usize {
            self.inner.num_players()
        }
        #[getter]
        fn num_threads(&self) -> usize {
            self.inner.num_threads()
        }
    }

    #[pyclass(name = "MatchSim", module = "sim_core._sim_core_v3")]
    struct PyMatchSim {
        inner: MatchSim,
        pad_pos_tuples: OnceLock<[Py<PyTuple>; NUM_BOOST_PADS]>,
    }

    #[pymethods]
    impl PyMatchSim {
        #[new]
        #[pyo3(signature = (num_blue, num_orange, seed = 1, collision_meshes_dir = "assets"))]
        fn new(
            py: Python<'_>,
            num_blue: usize,
            num_orange: usize,
            seed: u64,
            collision_meshes_dir: &str,
        ) -> PyResult<Self> {
            let dir = collision_meshes_dir.to_string();
            let sim = py
                .detach(|| MatchSim::new(num_blue, num_orange, seed, &dir))
                .map_err(map_err)?;
            Ok(Self {
                inner: sim,
                pad_pos_tuples: OnceLock::new(),
            })
        }

        #[pyo3(signature = (override_seed = None))]
        fn reset_kickoff(&mut self, override_seed: Option<u64>) -> Vec<usize> {
            self.inner.reset_kickoff(override_seed)
        }

        fn set_controls(&mut self, controls: Vec<[f32; 8]>) -> PyResult<()> {
            self.inner.set_controls(&controls).map_err(map_err)
        }

        fn set_car_controls(&mut self, player_idx: usize, controls: [f32; 8]) -> PyResult<()> {
            self.inner
                .set_car_controls_single(player_idx, controls)
                .map_err(map_err)
        }

        #[pyo3(signature = (n_ticks = 1))]
        fn step_ticks(&mut self, py: Python<'_>, n_ticks: usize) {
            py.detach(|| self.inner.step_ticks(n_ticks));
        }

        fn ball_scored_team(&self) -> i32 {
            self.inner.ball_scored_team()
        }

        fn apply_goal_explosion(&mut self, gx: f32, gy: f32, gz: f32) {
            self.inner.apply_goal_explosion(gx, gy, gz);
        }

        fn fill_all_obs(
            &self,
            out_entities_ptr: usize,
            out_entity_mask_ptr: usize,
            out_action_mask_ptr: usize,
        ) -> PyResult<()> {
            self.inner
                .fill_all_obs(out_entities_ptr, out_entity_mask_ptr, out_action_mask_ptr)
                .map_err(map_err)
        }

        fn capture_snapshot(&self) -> PyArenaSnapshot {
            PyArenaSnapshot {
                inner: self.inner.capture_snapshot(),
            }
        }

        fn get_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let snap = self.inner.capture_snapshot();
            let sym = self.inner.pad_symmetry();
            let touched = self.inner.touched_ball();

            let vec3_tuple = |v: Vec3Pod| (v.x, v.y, v.z);

            let k_pos = intern!(py, "pos");
            let k_vel = intern!(py, "vel");
            let k_ang_vel = intern!(py, "ang_vel");

            let ball = PyDict::new(py);
            ball.set_item(k_pos, vec3_tuple(snap.ball.pos))?;
            ball.set_item(k_vel, vec3_tuple(snap.ball.vel))?;
            ball.set_item(k_ang_vel, vec3_tuple(snap.ball.ang_vel))?;

            let k_team = intern!(py, "team");
            let k_forward = intern!(py, "forward");
            let k_right = intern!(py, "right");
            let k_up = intern!(py, "up");
            let k_boost = intern!(py, "boost");
            let k_is_on_ground = intern!(py, "is_on_ground");
            let k_has_jumped = intern!(py, "has_jumped");
            let k_has_double_jumped = intern!(py, "has_double_jumped");
            let k_has_flipped = intern!(py, "has_flipped");
            let k_is_flipping = intern!(py, "is_flipping");
            let k_is_supersonic = intern!(py, "is_supersonic");
            let k_world_contact = intern!(py, "world_contact");
            let k_ball_touched = intern!(py, "ball_touched");
            let k_is_demoed = intern!(py, "is_demoed");
            let k_demo_respawn_timer = intern!(py, "demo_respawn_timer");
            let k_air_time_since_jump = intern!(py, "air_time_since_jump");
            let k_has_flip_or_jump = intern!(py, "has_flip_or_jump");
            let k_last_controls = intern!(py, "last_controls");
            let k_controls = intern!(py, "controls");

            let n_cars = self.inner.num_players();
            let mut car_dicts = Vec::with_capacity(n_cars);
            for i in 0..n_cars {
                let c = &snap.cars[i];
                let cd = PyDict::new(py);
                cd.set_item(k_team, c.team as i32)?;
                cd.set_item(k_pos, vec3_tuple(c.pos))?;
                cd.set_item(k_vel, vec3_tuple(c.vel))?;
                cd.set_item(k_ang_vel, vec3_tuple(c.ang_vel))?;
                cd.set_item(k_forward, vec3_tuple(c.rot_mat.forward))?;
                cd.set_item(k_right, vec3_tuple(c.rot_mat.right))?;
                cd.set_item(k_up, vec3_tuple(c.rot_mat.up))?;
                cd.set_item(k_boost, c.boost)?;
                cd.set_item(k_is_on_ground, c.is_on_ground != 0)?;
                cd.set_item(k_has_jumped, c.has_jumped != 0)?;
                cd.set_item(k_has_double_jumped, c.has_double_jumped != 0)?;
                cd.set_item(k_has_flipped, c.has_flipped != 0)?;
                cd.set_item(k_is_flipping, c.is_flipping != 0)?;
                cd.set_item(k_is_supersonic, c.is_supersonic != 0)?;
                cd.set_item(k_world_contact, c.world_has_contact != 0)?;
                cd.set_item(k_ball_touched, touched[i])?;
                cd.set_item(k_is_demoed, c.is_demoed != 0)?;
                cd.set_item(k_demo_respawn_timer, c.demo_respawn_timer)?;
                cd.set_item(k_air_time_since_jump, c.air_time_since_jump)?;
                let has_flip_or_jump = (c.is_on_ground != 0)
                    || (c.has_jumped == 0)
                    || ((c.has_double_jumped == 0)
                        && (c.has_flipped == 0)
                        && c.air_time_since_jump < 1.25);
                cd.set_item(k_has_flip_or_jump, has_flip_or_jump)?;
                cd.set_item(
                    k_last_controls,
                    (
                        c.last_controls.throttle,
                        c.last_controls.steer,
                        c.last_controls.pitch,
                        c.last_controls.yaw,
                        c.last_controls.roll,
                        f32::from(c.last_controls.jump),
                        f32::from(c.last_controls.boost),
                        f32::from(c.last_controls.handbrake),
                    ),
                )?;
                cd.set_item(
                    k_controls,
                    (
                        c.controls.throttle,
                        c.controls.steer,
                        c.controls.pitch,
                        c.controls.yaw,
                        c.controls.roll,
                        f32::from(c.controls.jump),
                        f32::from(c.controls.boost),
                        f32::from(c.controls.handbrake),
                    ),
                )?;
                car_dicts.push(cd);
            }
            let cars = PyList::new(py, &car_dicts)?;

            let pad_pos_cache = self.pad_pos_tuples.get_or_init(|| {
                std::array::from_fn(|k| {
                    let p = sym.positions[k];
                    (p.x, p.y, p.z).into_pyobject(py).unwrap().unbind()
                })
            });
            let k_is_big = intern!(py, "is_big");
            let k_is_active = intern!(py, "is_active");
            let k_cooldown = intern!(py, "cooldown");

            let mut pad_dicts = Vec::with_capacity(NUM_BOOST_PADS);
            for k in 0..NUM_BOOST_PADS {
                let pd = PyDict::new(py);
                pd.set_item(k_pos, pad_pos_cache[k].bind(py))?;
                pd.set_item(k_is_big, sym.is_big[k] != 0)?;
                pd.set_item(k_is_active, snap.boost_pads[k].is_active != 0)?;
                pd.set_item(k_cooldown, snap.boost_pads[k].cooldown)?;
                pad_dicts.push(pd);
            }
            let pads = PyList::new(py, &pad_dicts)?;

            let out = PyDict::new(py);
            out.set_item(intern!(py, "tick_count"), snap.tick_count)?;
            out.set_item(intern!(py, "ball"), ball)?;
            out.set_item(intern!(py, "cars"), cars)?;
            out.set_item(intern!(py, "boost_pads"), pads)?;
            out.set_item(intern!(py, "ball_scored_team"), self.inner.ball_scored_team())?;
            out.set_item(
                intern!(py, "last_touch_player"),
                self.inner.last_touch_player().map(|v| v as i32),
            )?;
            out.set_item(
                intern!(py, "last_touch_team"),
                self.inner.last_touch_team().map(i32::from),
            )?;
            Ok(out)
        }

        #[getter]
        fn num_blue(&self) -> usize {
            self.inner.num_blue()
        }
        #[getter]
        fn num_orange(&self) -> usize {
            self.inner.num_orange()
        }
        #[getter]
        fn num_players(&self) -> usize {
            self.inner.num_players()
        }
        #[getter]
        fn tick_count(&self) -> u64 {
            self.inner.tick_count()
        }
        #[getter]
        fn last_touch_player(&self) -> Option<usize> {
            self.inner.last_touch_player()
        }
        #[getter]
        fn last_touch_team(&self) -> Option<u8> {
            self.inner.last_touch_team()
        }
    }

    #[pyfunction]
    #[pyo3(signature = (collision_meshes_dir, silent = true))]
    fn init_rocketsim(py: Python<'_>, collision_meshes_dir: String, silent: bool) -> PyResult<()> {
        py.detach(|| rust_init_rocketsim(&collision_meshes_dir, silent))
            .map_err(map_err)
    }

    #[pyfunction]
    fn mirror_snapshot(snapshot: &PyArenaSnapshot) -> PyArenaSnapshot {
        PyArenaSnapshot {
            inner: mirror_snapshot_left_right(&snapshot.inner, BoostPadSymmetry::default_soccar()),
        }
    }

    #[pyfunction]
    fn swap_snapshot_teams(snapshot: &PyArenaSnapshot) -> PyArenaSnapshot {
        PyArenaSnapshot {
            inner: rust_swap_snapshot_teams(&snapshot.inner, BoostPadSymmetry::default_soccar()),
        }
    }

    #[pyfunction]
    fn fill_obs_from_snapshot(
        snapshot: &PyArenaSnapshot,
        ego_idx: isize,
        out_entities_ptr: usize,
        out_mask_ptr: usize,
    ) -> PyResult<()> {
        let n_players =
            usize::from(snapshot.inner.num_blue) + usize::from(snapshot.inner.num_orange);
        if ego_idx < 0 || (ego_idx as usize) >= n_players {
            return Err(PyIndexError::new_err(
                "fill_obs_from_snapshot: ego_idx out of range",
            ));
        }
        if out_entities_ptr == 0 || out_mask_ptr == 0 {
            return Err(PyValueError::new_err(
                "fill_obs_from_snapshot: received null output pointer",
            ));
        }
        let ent_slice = unsafe {
            std::slice::from_raw_parts_mut(
                out_entities_ptr as *mut f32,
                ENTITY_COUNT * ENTITY_DIM,
            )
        };
        let mask_slice =
            unsafe { std::slice::from_raw_parts_mut(out_mask_ptr as *mut u8, ENTITY_COUNT) };
        build_entity_obs_from_snapshot(
            &snapshot.inner,
            ego_idx as usize,
            BoostPadSymmetry::default_soccar(),
            ent_slice,
            mask_slice,
        );
        Ok(())
    }

    #[pyfunction]
    fn snapshot_summary<'py>(py: Python<'py>, snapshot: &PyArenaSnapshot) -> PyResult<Bound<'py, PyDict>> {
        let snap = &snapshot.inner;
        let d = PyDict::new(py);
        d.set_item(intern!(py, "num_blue"), snap.num_blue as i32)?;
        d.set_item(intern!(py, "num_orange"), snap.num_orange as i32)?;
        d.set_item(intern!(py, "tick_count"), snap.tick_count)?;
        d.set_item(
            intern!(py, "ball_pos"),
            (snap.ball.pos.x, snap.ball.pos.y, snap.ball.pos.z),
        )?;
        d.set_item(
            intern!(py, "ball_vel"),
            (snap.ball.vel.x, snap.ball.vel.y, snap.ball.vel.z),
        )?;
        let n = (usize::from(snap.num_blue) + usize::from(snap.num_orange)).min(MAX_CARS);
        let car_pos = PyList::new(
            py,
            (0..n).map(|i| (snap.cars[i].pos.x, snap.cars[i].pos.y, snap.cars[i].pos.z)),
        )?;
        d.set_item(intern!(py, "car_pos"), car_pos)?;
        Ok(d)
    }

    fn parse_vec3_tuple(obj: &Bound<'_, PyAny>) -> PyResult<Vec3Pod> {
        let t = obj.cast::<PyTuple>()?;
        if t.len() < 3 {
            return Err(PyValueError::new_err("Expected 3-element vector tuple"));
        }
        Ok(Vec3Pod::new(
            t.get_item(0)?.extract::<f32>()?,
            t.get_item(1)?.extract::<f32>()?,
            t.get_item(2)?.extract::<f32>()?,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyfunction]
    #[pyo3(signature = (
        num_blue,
        num_orange,
        tick_count,
        ball_pos,
        ball_vel,
        ball_ang_vel,
        cars,
        boost_pads = None
    ))]
    fn build_snapshot_from_state(
        num_blue: i32,
        num_orange: i32,
        tick_count: u64,
        ball_pos: &Bound<'_, PyTuple>,
        ball_vel: &Bound<'_, PyTuple>,
        ball_ang_vel: &Bound<'_, PyTuple>,
        cars: &Bound<'_, PyList>,
        boost_pads: Option<&Bound<'_, PyList>>,
    ) -> PyResult<PyArenaSnapshot> {
        if !(1..=3).contains(&num_blue) || !(1..=3).contains(&num_orange) {
            return Err(PyValueError::new_err(
                "build_snapshot_from_state: team sizes must be 1..3",
            ));
        }
        if cars.len() != (num_blue + num_orange) as usize {
            return Err(PyValueError::new_err(
                "build_snapshot_from_state: cars length mismatch",
            ));
        }
        let mut snap = ArenaSnapshot::default();
        snap.version = 1;
        snap.num_blue = num_blue as u8;
        snap.num_orange = num_orange as u8;
        snap.tick_count = tick_count;

        snap.ball.pos = parse_vec3_tuple(ball_pos.as_any())?;
        snap.ball.vel = parse_vec3_tuple(ball_vel.as_any())?;
        snap.ball.ang_vel = parse_vec3_tuple(ball_ang_vel.as_any())?;
        snap.ball.rot_mat = Mat3Pod::identity();

        for (i, item) in cars.iter().enumerate() {
            let cd = item.cast::<PyDict>()?;
            let dst = &mut snap.cars[i];
            let team_val = cd
                .get_item("team")?
                .ok_or_else(|| PyValueError::new_err("car dict missing `team`"))?
                .extract::<i32>()?;
            dst.team = team_val as u8;
            dst.active = 1;
            dst.pos = parse_vec3_tuple(
                &cd.get_item("pos")?
                    .ok_or_else(|| PyValueError::new_err("car dict missing `pos`"))?,
            )?;
            dst.vel = parse_vec3_tuple(
                &cd.get_item("vel")?
                    .ok_or_else(|| PyValueError::new_err("car dict missing `vel`"))?,
            )?;
            dst.ang_vel = parse_vec3_tuple(
                &cd.get_item("ang_vel")?
                    .ok_or_else(|| PyValueError::new_err("car dict missing `ang_vel`"))?,
            )?;

            if let (Some(fwd), Some(right), Some(up)) = (
                cd.get_item("forward")?,
                cd.get_item("right")?,
                cd.get_item("up")?,
            ) {
                dst.rot_mat.forward = parse_vec3_tuple(&fwd)?;
                dst.rot_mat.right = parse_vec3_tuple(&right)?;
                dst.rot_mat.up = parse_vec3_tuple(&up)?;
            } else {
                let yaw = match cd.get_item("yaw")? {
                    Some(v) => v.extract::<f32>()?,
                    None => 0.0,
                };
                let pitch = match cd.get_item("pitch")? {
                    Some(v) => v.extract::<f32>()?,
                    None => 0.0,
                };
                let roll = match cd.get_item("roll")? {
                    Some(v) => v.extract::<f32>()?,
                    None => 0.0,
                };
                dst.rot_mat = Mat3Pod::from_mat3a(rotator_to_rotmat(pitch, yaw, roll));
            }

            dst.boost = match cd.get_item("boost")? {
                Some(v) => v.extract::<f32>()?,
                None => 33.333333,
            };
            dst.is_on_ground = match cd.get_item("is_on_ground")? {
                Some(v) => u8::from(v.extract::<bool>()?),
                None => 1,
            };
            dst.has_jumped = match cd.get_item("has_jumped")? {
                Some(v) => u8::from(v.extract::<bool>()?),
                None => 0,
            };
            dst.has_double_jumped = match cd.get_item("has_double_jumped")? {
                Some(v) => u8::from(v.extract::<bool>()?),
                None => 0,
            };
            dst.has_flipped = match cd.get_item("has_flipped")? {
                Some(v) => u8::from(v.extract::<bool>()?),
                None => 0,
            };
            dst.is_demoed = match cd.get_item("is_demoed")? {
                Some(v) => u8::from(v.extract::<bool>()?),
                None => 0,
            };
            dst.demo_respawn_timer = match cd.get_item("demo_respawn_timer")? {
                Some(v) => v.extract::<f32>()?,
                None => 0.0,
            };
            dst.is_supersonic = match cd.get_item("is_supersonic")? {
                Some(v) => u8::from(v.extract::<bool>()?),
                None => 0,
            };
        }

        for pad in &mut snap.boost_pads {
            pad.is_active = 1;
            pad.cooldown = 0.0;
        }
        if let Some(pads_list) = boost_pads {
            for (k, item) in pads_list.iter().take(NUM_BOOST_PADS).enumerate() {
                let pt = item.cast::<PyTuple>()?;
                snap.boost_pads[k].is_active = u8::from(pt.get_item(0)?.extract::<bool>()?);
                snap.boost_pads[k].cooldown = pt.get_item(1)?.extract::<f32>()?;
            }
        }

        Ok(PyArenaSnapshot { inner: snap })
    }

    #[pyfunction]
    fn action_table_90() -> Vec<[f32; 8]> {
        let ap = Action90V2::instance();
        (0..NUM_ACTIONS_90V2)
            .map(|i| {
                let c = ap.to_controls(i);
                [
                    c.throttle,
                    c.steer,
                    c.pitch,
                    c.yaw,
                    c.roll,
                    if c.jump { 1.0 } else { 0.0 },
                    if c.boost { 1.0 } else { 0.0 },
                    if c.handbrake { 1.0 } else { 0.0 },
                ]
            })
            .collect()
    }

    #[pymodule]
    fn _sim_core_v3(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add(
            "__doc__",
            "RocketSim v3 (Rust + PyO3) simulation core for agudo2 (zero Torch/CUDA linkage)",
        )?;
        m.add("ENTITY_COUNT", ENTITY_COUNT)?;
        m.add("ENTITY_DIM", ENTITY_DIM)?;
        m.add("NUM_ACTIONS", NUM_ACTIONS_90V2)?;
        m.add("MAX_CARS", MAX_CARS)?;
        m.add("NUM_BOOST_PADS", NUM_BOOST_PADS)?;
        m.add("TERMINAL_NOT_TERMINAL", i32::from(TERMINAL_NOT_TERMINAL))?;
        m.add("TERMINAL_NORMAL", i32::from(TERMINAL_NORMAL))?;
        m.add("TERMINAL_TRUNCATED", i32::from(TERMINAL_TRUNCATED))?;
        m.add("SETTER_KICKOFF", SETTER_KICKOFF)?;
        m.add("SETTER_PROCEDURAL", SETTER_PROCEDURAL)?;
        m.add("SETTER_SNAPSHOT", SETTER_SNAPSHOT)?;
        m.add("SNAPSHOT_BYTES", SNAPSHOT_BYTES)?;

        m.add_function(wrap_pyfunction!(init_rocketsim, m)?)?;
        m.add_function(wrap_pyfunction!(mirror_snapshot, m)?)?;
        m.add_function(wrap_pyfunction!(swap_snapshot_teams, m)?)?;
        m.add_function(wrap_pyfunction!(fill_obs_from_snapshot, m)?)?;
        m.add_function(wrap_pyfunction!(snapshot_summary, m)?)?;
        m.add_function(wrap_pyfunction!(build_snapshot_from_state, m)?)?;
        m.add_function(wrap_pyfunction!(action_table_90, m)?)?;

        m.add_class::<PyRewardConfig>()?;
        m.add_class::<PySimConfig>()?;
        m.add_class::<PyGroupBufferPointers>()?;
        m.add_class::<PyArenaSnapshot>()?;
        m.add_class::<PySimGroup>()?;
        m.add_class::<PyMatchSim>()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use rocketsim::{
        Arena, ArenaConfig, BallState, CarBodyConfig, CarState, GameMode, Team, Vec3A,
    };

    use crate::action_90v2::{Action90V2, NUM_ACTIONS_90V2, NUM_GROUND_ACTIONS_90V2};
    use crate::arena_group::{GroupBufferPointers, SimConfig, SimGroup, init_rocketsim};
    use crate::obs_entity::{ENTITY_COUNT, ENTITY_DIM, build_entity_obs_from_snapshot};
    use crate::rewards::{
        ArenaRewardState, RewardConfig, TERMINAL_NORMAL, TERMINAL_NOT_TERMINAL, TERMINAL_TRUNCATED,
    };
    use crate::setters::{SETTER_KICKOFF, SETTER_PROCEDURAL, SETTER_SNAPSHOT};
    use crate::snapshot::{
        ArenaSnapshot, BoostPadSymmetry, MAX_BALL_ANG_VEL, MAX_CAR_ANG_VEL, Mat3Pod,
        NUM_BOOST_PADS, SNAPSHOT_BYTES, Vec3Pod, apply_snapshot, mirror_snapshot_left_right,
        rotmat_to_euler, rotator_to_rotmat, swap_snapshot_teams,
    };

    fn repo_assets_dir() -> String {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let assets = manifest.join("..").join("..").join("assets");
        assets
            .canonicalize()
            .expect("missing ../../assets")
            .to_string_lossy()
            .into_owned()
    }

    #[test]
    fn test_action_90v2_layout_and_mirror() {
        let ap = Action90V2::instance();

        let mut dry_ground = CarState::default();
        dry_ground.set_contact_flags(true, [true; 4]);
        dry_ground.boost = 0.0;
        let mut dry_mask = [0u8; NUM_ACTIONS_90V2];
        ap.write_action_mask(&dry_ground, &mut dry_mask);
        assert!(dry_mask[..NUM_GROUND_ACTIONS_90V2].iter().any(|&v| v == 1));
        assert!(
            dry_mask[NUM_GROUND_ACTIONS_90V2..]
                .iter()
                .enumerate()
                .all(|(k, &v)| {
                    let act = ap.to_controls(NUM_GROUND_ACTIONS_90V2 + k);
                    if act.jump && !act.boost { v == 1 } else { v == 0 }
                })
        );

        let mut dry_spent_air = CarState::default();
        dry_spent_air.set_contact_flags(false, [false; 4]);
        dry_spent_air.has_jumped = true;
        dry_spent_air.has_flipped = true;
        dry_spent_air.air_time_since_jump = 2.0;
        dry_spent_air.boost = 0.0;
        let mut spent_mask = [0u8; NUM_ACTIONS_90V2];
        ap.write_action_mask(&dry_spent_air, &mut spent_mask);
        for i in 0..NUM_ACTIONS_90V2 {
            let act = ap.to_controls(i);
            if act.boost {
                assert_eq!(spent_mask[i], 0);
            }
            if act.jump {
                assert_eq!(spent_mask[i], 0);
            }
        }

        let mut air_boost = CarState::default();
        air_boost.set_contact_flags(false, [false; 4]);
        air_boost.has_jumped = true;
        air_boost.has_flipped = true;
        air_boost.air_time_since_jump = 2.0;
        air_boost.boost = 50.0;
        let mut air_mask = [0u8; NUM_ACTIONS_90V2];
        ap.write_action_mask(&air_boost, &mut air_mask);
        for &restored in &[6usize, 8, 10, 14, 18, 22] {
            assert_eq!(air_mask[restored], 1, "restored index {restored}");
        }

        for i in 0..NUM_ACTIONS_90V2 {
            let m = ap.mirror_index(i);
            assert_eq!(ap.mirror_index(m), i);
            let a = ap.to_controls(i);
            let b = ap.to_controls(m);
            assert_eq!(b.steer, -a.steer);
            assert_eq!(b.yaw, -a.yaw);
            assert_eq!(b.roll, -a.roll);
            assert_eq!(b.pitch, a.pitch);
            assert_eq!(b.throttle, a.throttle);
            assert_eq!(b.jump, a.jump);
            assert_eq!(b.boost, a.boost);
            assert_eq!(b.handbrake, a.handbrake);
        }
    }

    #[test]
    fn test_euler_rotmat_roundtrip() {
        for &(p, y, r) in &[(0.0f32, 0.75, 0.0), (0.3, -1.2, 2.95), (-0.4, 2.1, -3.0)] {
            let m = rotator_to_rotmat(p, y, r);
            let (p2, y2, r2) = rotmat_to_euler(m);
            assert!((p - p2).abs() < 1e-5);
            assert!((y - y2).abs() < 1e-5);
            assert!((r - r2).abs() < 1e-5);
        }
    }

    #[test]
    fn test_pad_mapping_matches_live_arena() {
        init_rocketsim(&repo_assets_dir(), true).unwrap();
        let arena = Arena::try_new_with_config(ArenaConfig::new(GameMode::Soccar)).unwrap();
        let live_sym = BoostPadSymmetry::from_arena(&arena);
        let def_sym = BoostPadSymmetry::default_soccar();
        assert_eq!(live_sym.canon_to_v3, def_sym.canon_to_v3);
        assert_eq!(live_sym.v3_to_canon, def_sym.v3_to_canon);

        for i in 0..NUM_BOOST_PADS {
            assert_eq!(def_sym.mirror_x[def_sym.mirror_x[i]], i);
            assert_eq!(def_sym.swap_teams[def_sym.swap_teams[i]], i);
        }
    }

    #[test]
    fn test_rewards_boundary_pbrs() {
        let mut cfg = RewardConfig::default();
        cfg.goal_weight = 1.0;
        cfg.first_touch_weight = 0.25;
        cfg.target_distance_weight = 0.05;
        cfg.ball_progress_weight = 0.10;
        cfg.normalization_distance = 12000.0;
        cfg.potential_gamma = 0.99;

        let mut c0 = CarState::default();
        c0.phys.pos = Vec3A::new(0.0, -2000.0, 17.0);
        let mut c1 = CarState::default();
        c1.phys.pos = Vec3A::new(0.0, 2000.0, 17.0);
        let teams = [Team::Blue, Team::Orange];

        let mut b0 = BallState::DEFAULT;
        b0.phys.pos = Vec3A::new(0.0, 0.0, 93.15);

        let mut st_norm = ArenaRewardState::default();
        st_norm.reset(2, &[&c0, &c1], &teams, &b0, &cfg);
        let mut st_trunc = st_norm.clone();

        let mut b1 = BallState::DEFAULT;
        b1.phys.pos = Vec3A::new(0.0, 5200.0, 150.0);

        let mut r_norm = [0.0f32; 4];
        let mut r_trunc = [0.0f32; 4];
        st_norm.compute(
            2,
            &[&c0, &c1],
            &teams,
            &[true, false],
            &b1,
            true,
            TERMINAL_NORMAL,
            &cfg,
            &mut r_norm,
        );
        st_trunc.compute(
            2,
            &[&c0, &c1],
            &teams,
            &[true, false],
            &b1,
            false,
            TERMINAL_TRUNCATED,
            &cfg,
            &mut r_trunc,
        );

        assert_eq!(r_norm[0], 1.0);
        assert_eq!(r_norm[2], -1.0);
        assert_eq!(r_trunc[0], 0.0);
        assert!(r_trunc[1] > r_norm[1]);
    }

    #[test]
    fn test_snapshot_bytes_and_symmetry_involution() {
        let mut snap = ArenaSnapshot::default();
        snap.num_blue = 1;
        snap.num_orange = 1;
        snap.tick_count = 42;
        snap.ball.pos = Vec3Pod::new(100.0, 200.0, 150.0);
        snap.cars[0].team = 0;
        snap.cars[0].pos = Vec3Pod::new(-300.0, -500.0, 17.0);
        snap.cars[0].rot_mat = Mat3Pod::from_mat3a(rotator_to_rotmat(0.1, 0.8, -0.2));
        snap.cars[1].team = 1;
        snap.cars[1].pos = Vec3Pod::new(300.0, 500.0, 17.0);
        snap.cars[1].rot_mat = Mat3Pod::from_mat3a(rotator_to_rotmat(0.1, -2.3, 0.2));

        let raw = snap.to_bytes();
        assert_eq!(raw.len(), SNAPSHOT_BYTES);
        let decoded = ArenaSnapshot::from_bytes(&raw).unwrap();
        assert_eq!(decoded.tick_count, 42);

        let sym = BoostPadSymmetry::default_soccar();
        let mir = mirror_snapshot_left_right(&snap, sym);
        let mir2 = mirror_snapshot_left_right(&mir, sym);
        assert_eq!(mir2.ball.pos, snap.ball.pos);

        let sw = swap_snapshot_teams(&snap, sym);
        let sw2 = swap_snapshot_teams(&sw, sym);
        assert_eq!(sw2.cars[0].pos, snap.cars[0].pos);

        let mut e0 = vec![0.0f32; ENTITY_COUNT * ENTITY_DIM];
        let mut m0 = vec![0u8; ENTITY_COUNT];
        let mut e1 = vec![0.0f32; ENTITY_COUNT * ENTITY_DIM];
        let mut m1 = vec![0u8; ENTITY_COUNT];
        build_entity_obs_from_snapshot(&snap, 0, sym, &mut e0, &mut m0);
        build_entity_obs_from_snapshot(&sw, 1, sym, &mut e1, &mut m1);
        assert_eq!(m0, m1);
        for (a, b) in e0.iter().zip(e1.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn test_simgroup_determinism_and_truncation() {
        init_rocketsim(&repo_assets_dir(), true).unwrap();

        let make_run = |seed: u64| -> (Vec<f32>, Vec<f32>) {
            let mut cfg = SimConfig::default();
            cfg.num_arenas = 4;
            cfg.team_size = 2;
            cfg.num_threads = 2;
            cfg.tick_skip = 8;
            cfg.action_delay = 7;
            cfg.no_touch_seconds = 0.0;
            cfg.max_episode_seconds = 0.2; // 24 ticks = 3 steps -> truncates on step 3
            cfg.collision_meshes_dir = repo_assets_dir();

            let mut grp = SimGroup::new(cfg, seed).unwrap();
            let p = grp.num_players();
            let mut entities = vec![0.0f32; p * ENTITY_COUNT * ENTITY_DIM];
            let mut entity_mask = vec![0u8; p * ENTITY_COUNT];
            let mut action_mask = vec![0u8; p * NUM_ACTIONS_90V2];
            let actions = vec![0i32; p];
            let mut rewards = vec![0.0f32; p * 2];
            let mut terminals = vec![0i8; p];
            let mut boot_indices = vec![0i32; p];
            let mut boot_entities = vec![0.0f32; p * ENTITY_COUNT * ENTITY_DIM];
            let mut boot_entity_mask = vec![0u8; p * ENTITY_COUNT];

            let mut ptrs = GroupBufferPointers::default();
            ptrs.set_ptrs(
                entities.as_mut_ptr() as usize,
                entity_mask.as_mut_ptr() as usize,
                action_mask.as_mut_ptr() as usize,
                actions.as_ptr() as usize,
                rewards.as_mut_ptr() as usize,
                terminals.as_mut_ptr() as usize,
                boot_indices.as_mut_ptr() as usize,
                boot_entities.as_mut_ptr() as usize,
                boot_entity_mask.as_mut_ptr() as usize,
                0,
                0,
            );
            grp.bind_buffers(ptrs).unwrap();
            grp.reset_all().unwrap();

            let mut last_boot = 0;
            for _ in 0..3 {
                grp.step_first_half_async().unwrap();
                grp.sync().unwrap();
                grp.step_second_half_async().unwrap();
                last_boot = grp.sync().unwrap();
            }
            assert_eq!(last_boot, p);
            assert!(terminals.iter().all(|&t| t == TERMINAL_TRUNCATED));
            (entities, rewards)
        };

        let (e_a, r_a) = make_run(12345);
        let (e_b, r_b) = make_run(12345);
        assert_eq!(e_a, e_b);
        assert_eq!(r_a, r_b);

        // Smoke-check 3v3 & direct controls
        let mut cfg3 = SimConfig::default();
        cfg3.num_arenas = 2;
        cfg3.team_size = 3;
        cfg3.use_direct_controls = true;
        cfg3.collision_meshes_dir = repo_assets_dir();
        let mut grp3 = SimGroup::new(cfg3, 99).unwrap();
        let p3 = grp3.num_players();
        assert_eq!(p3, 12);
        let mut entities = vec![0.0f32; p3 * ENTITY_COUNT * ENTITY_DIM];
        let mut entity_mask = vec![0u8; p3 * ENTITY_COUNT];
        let mut action_mask = vec![0u8; p3 * NUM_ACTIONS_90V2];
        let controls = vec![1.0f32; p3 * 8];
        let mut rewards = vec![0.0f32; p3 * 2];
        let mut terminals = vec![0i8; p3];
        let mut boot_indices = vec![0i32; p3];
        let mut boot_entities = vec![0.0f32; p3 * ENTITY_COUNT * ENTITY_DIM];
        let mut boot_entity_mask = vec![0u8; p3 * ENTITY_COUNT];

        let mut ptrs = GroupBufferPointers::default();
        ptrs.set_ptrs(
            entities.as_mut_ptr() as usize,
            entity_mask.as_mut_ptr() as usize,
            action_mask.as_mut_ptr() as usize,
            0,
            rewards.as_mut_ptr() as usize,
            terminals.as_mut_ptr() as usize,
            boot_indices.as_mut_ptr() as usize,
            boot_entities.as_mut_ptr() as usize,
            boot_entity_mask.as_mut_ptr() as usize,
            controls.as_ptr() as usize,
            0,
        );
        grp3.bind_buffers(ptrs).unwrap();
        grp3.reset_all().unwrap();
        grp3.step_first_half_async().unwrap();
        grp3.sync().unwrap();
        grp3.step_second_half_async().unwrap();
        grp3.sync().unwrap();
        let snap3 = grp3.capture_snapshot(0).unwrap();
        assert_eq!(snap3.num_blue, 3);
        assert_eq!(snap3.num_orange, 3);
        let _ = (CarBodyConfig::OCTANE, Arena::step_tick);
    }

    #[test]
    fn test_match_sim_uneven_2v3_kickoff_and_obs() {
        init_rocketsim(&repo_assets_dir(), true).unwrap();
        let mut sim = crate::match_sim::MatchSim::new(2, 3, 42, &repo_assets_dir()).unwrap();
        assert_eq!(sim.num_blue(), 2);
        assert_eq!(sim.num_orange(), 3);
        assert_eq!(sim.num_players(), 5);

        let slots = sim.reset_kickoff(Some(77));
        assert_eq!(slots.len(), 3);

        let snap = sim.capture_snapshot();
        assert_eq!(snap.num_blue, 2);
        assert_eq!(snap.num_orange, 3);
        // First 2 cars on Blue and first 2 cars on Orange must mirror each other across (0, 0).
        for k in 0..2 {
            let b = snap.cars[k].pos;
            let o = snap.cars[2 + k].pos;
            assert!((b.x + o.x).abs() < 1e-2);
            assert!((b.y + o.y).abs() < 1e-2);
            assert!((snap.cars[k].boost - 33.333333).abs() < 0.1);
            assert!((snap.cars[2 + k].boost - 33.333333).abs() < 0.1);
        }
        // Third Orange car must occupy a distinct valid kickoff spawn.
        let o2 = snap.cars[4].pos;
        for k in 0..2 {
            let o = snap.cars[2 + k].pos;
            let dist = ((o2.x - o.x).powi(2) + (o2.y - o.y).powi(2)).sqrt();
            assert!(dist > 200.0, "distinct kickoff spawns expected");
        }

        let mut ents = vec![0.0f32; 5 * ENTITY_COUNT * ENTITY_DIM];
        let mut emask = vec![0u8; 5 * ENTITY_COUNT];
        let mut amask = vec![0u8; 5 * NUM_ACTIONS_90V2];
        sim.fill_all_obs(
            ents.as_mut_ptr() as usize,
            emask.as_mut_ptr() as usize,
            amask.as_mut_ptr() as usize,
        )
        .unwrap();

        // Blue car 0 has 1 teammate (slot 2 active, slot 3 inactive) and 3 opponents (slots 4,5,6 active)
        assert_eq!(emask[2], 1);
        assert_eq!(emask[3], 0);
        assert_eq!(emask[4], 1);
        assert_eq!(emask[5], 1);
        assert_eq!(emask[6], 1);

        // Orange car 0 (player_idx=2) has 2 teammates (slots 2,3 active) and 2 opponents (slots 4,5 active, slot 6 inactive)
        let o_base = 2 * ENTITY_COUNT;
        assert_eq!(emask[o_base + 2], 1);
        assert_eq!(emask[o_base + 3], 1);
        assert_eq!(emask[o_base + 4], 1);
        assert_eq!(emask[o_base + 5], 1);
        assert_eq!(emask[o_base + 6], 0);

        // Step with forward boost controls and verify ball_scored_team / goal explosion don't panic
        sim.set_controls(&[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]; 5])
            .unwrap();
        sim.step_ticks(30);
        assert_eq!(sim.tick_count(), 30);
        sim.apply_goal_explosion(0.0, 5120.0, 200.0);
        sim.step_ticks(5);
        assert_eq!(sim.tick_count(), 35);
    }

    #[test]
    fn test_action90_mask_zero_boost_with_jump() {
        let ap = Action90V2::instance();

        // Case 1: Grounded with boost == 0 (allow_jump == true)
        let mut dry_ground = CarState::default();
        dry_ground.set_contact_flags(true, [true; 4]);
        dry_ground.boost = 0.0;
        let mut mask = [0u8; NUM_ACTIONS_90V2];
        ap.write_action_mask(&dry_ground, &mut mask);
        for i in 0..NUM_ACTIONS_90V2 {
            let c = ap.to_controls(i);
            if c.boost {
                assert_eq!(
                    mask[i], 0,
                    "dry ground action {i} (jump={}, boost=true) must be masked out",
                    c.jump
                );
            } else if c.jump {
                assert_eq!(mask[i], 1, "dry ground jump-only action {i} must be allowed");
            }
        }

        // Case 2: Airborne with flip available and boost == 0 (allow_jump == true)
        let mut dry_air_flip = CarState::default();
        dry_air_flip.set_contact_flags(false, [false; 4]);
        dry_air_flip.has_jumped = true;
        dry_air_flip.has_double_jumped = false;
        dry_air_flip.has_flipped = false;
        dry_air_flip.air_time_since_jump = 0.2;
        dry_air_flip.boost = 0.0;
        let mut air_mask = [0u8; NUM_ACTIONS_90V2];
        ap.write_action_mask(&dry_air_flip, &mut air_mask);
        for i in 0..NUM_ACTIONS_90V2 {
            let c = ap.to_controls(i);
            if c.boost {
                assert_eq!(
                    air_mask[i], 0,
                    "dry air action {i} (jump={}, boost=true) must be masked out",
                    c.jump
                );
            } else if c.jump {
                assert_eq!(
                    air_mask[i], 1,
                    "dry air flip jump-only action {i} must be allowed"
                );
            }
        }

        // Case 3: Grounded with boost > 0 MUST still allow jump=1 & boost=1 actions
        let mut wet_ground = dry_ground.clone();
        wet_ground.boost = 33.0;
        let mut wet_mask = [0u8; NUM_ACTIONS_90V2];
        ap.write_action_mask(&wet_ground, &mut wet_mask);
        let mut jump_boost_count = 0usize;
        for i in 0..NUM_ACTIONS_90V2 {
            let c = ap.to_controls(i);
            if c.jump && c.boost {
                assert_eq!(wet_mask[i], 1, "boosted jump+boost action {i} must be allowed");
                jump_boost_count += 1;
            }
        }
        assert!(jump_boost_count > 0);
    }

    #[test]
    fn test_apply_snapshot_clamps_ang_vel() {
        init_rocketsim(&repo_assets_dir(), true).unwrap();
        let mut arena = Arena::try_new_with_config(ArenaConfig::new(GameMode::Soccar)).unwrap();
        let c0 = arena.add_car(Team::Blue, CarBodyConfig::OCTANE);
        let c1 = arena.add_car(Team::Orange, CarBodyConfig::OCTANE);
        let ordered = [c0, c1];
        let mut jumped = [false; 2];
        let mut jtimes = [0.0f32; 2];
        let mut ftimes = [0.0f32; 2];
        let mut was_flip = [false; 2];

        let mut snap = ArenaSnapshot::default();
        snap.version = 1;
        snap.num_blue = 1;
        snap.num_orange = 1;
        snap.ball.pos = Vec3Pod::new(0.0, 0.0, 200.0);
        snap.ball.ang_vel = Vec3Pod::new(300.0, 400.0, 0.0); // norm = 500 -> should clamp to 6.0 (3.6, 4.8, 0.0)
        snap.cars[0].team = 0;
        snap.cars[0].pos = Vec3Pod::new(0.0, -1000.0, 17.0);
        snap.cars[0].rot_mat = Mat3Pod::identity();
        snap.cars[0].ang_vel = Vec3Pod::new(0.0, 0.0, -550.0); // norm = 550 -> should clamp to (0, 0, -5.5)
        snap.cars[1].team = 1;
        snap.cars[1].pos = Vec3Pod::new(0.0, 1000.0, 17.0);
        snap.cars[1].rot_mat = Mat3Pod::identity();
        snap.cars[1].ang_vel = Vec3Pod::new(1.0, 2.0, 1.0); // norm = sqrt(6) < 5.5 -> unchanged

        apply_snapshot(
            &mut arena,
            &ordered,
            &mut jumped,
            &mut jtimes,
            &mut ftimes,
            &mut was_flip,
            BoostPadSymmetry::default_soccar(),
            &snap,
        )
        .unwrap();

        let ball_w = arena.get_ball_state().phys.ang_vel;
        assert!((ball_w.length() - MAX_BALL_ANG_VEL).abs() < 1e-4);
        assert!((ball_w.x - 3.6).abs() < 1e-4);
        assert!((ball_w.y - 4.8).abs() < 1e-4);
        assert!(ball_w.z.abs() < 1e-5);

        let car0_w = arena.get_car_state(c0).phys.ang_vel;
        assert!((car0_w.length() - MAX_CAR_ANG_VEL).abs() < 1e-4);
        assert!((car0_w.z + MAX_CAR_ANG_VEL).abs() < 1e-4);

        let car1_w = arena.get_car_state(c1).phys.ang_vel;
        assert!((car1_w.x - 1.0).abs() < 1e-5);
        assert!((car1_w.y - 2.0).abs() < 1e-5);
        assert!((car1_w.z - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_per_arena_kickoff_vs_subgame_timeout_and_setter_modes() {
        init_rocketsim(&repo_assets_dir(), true).unwrap();

        let mut cfg = SimConfig::default();
        cfg.num_arenas = 16;
        cfg.team_size = 1;
        cfg.num_threads = 2;
        cfg.tick_skip = 8;
        cfg.action_delay = 0;
        cfg.no_touch_seconds = 0.0; // isolate episode timeout first
        cfg.max_episode_seconds = 0.4; // 48 ticks = 6 steps (kickoff)
        cfg.subgame_max_episode_seconds = 0.2; // 24 ticks = 3 steps (subgame/snapshot)
        cfg.collision_meshes_dir = repo_assets_dir();

        let mut grp = SimGroup::new(cfg, 777).unwrap();
        let n_arenas = grp.num_arenas();
        let p = grp.num_players();
        let mut entities = vec![0.0f32; p * ENTITY_COUNT * ENTITY_DIM];
        let mut entity_mask = vec![0u8; p * ENTITY_COUNT];
        let mut action_mask = vec![0u8; p * NUM_ACTIONS_90V2];
        let actions = vec![8i32; p]; // coast (no movement -> no ball touch, no goal)
        let mut rewards = vec![0.0f32; p * 2];
        let mut terminals = vec![0i8; p];
        let mut boot_indices = vec![0i32; p];
        let mut boot_entities = vec![0.0f32; p * ENTITY_COUNT * ENTITY_DIM];
        let mut boot_entity_mask = vec![0u8; p * ENTITY_COUNT];
        let mut setter_modes = vec![255u8; n_arenas];

        let mut ptrs = GroupBufferPointers::default();
        ptrs.set_ptrs(
            entities.as_mut_ptr() as usize,
            entity_mask.as_mut_ptr() as usize,
            action_mask.as_mut_ptr() as usize,
            actions.as_ptr() as usize,
            rewards.as_mut_ptr() as usize,
            terminals.as_mut_ptr() as usize,
            boot_indices.as_mut_ptr() as usize,
            boot_entities.as_mut_ptr() as usize,
            boot_entity_mask.as_mut_ptr() as usize,
            0,
            setter_modes.as_mut_ptr() as usize,
        );
        grp.bind_buffers(ptrs).unwrap();

        // Build a calm snapshot where cars and ball won't score or touch while coasting
        let mut snap = ArenaSnapshot::default();
        snap.version = 1;
        snap.num_blue = 1;
        snap.num_orange = 1;
        snap.ball.pos = Vec3Pod::new(0.0, 0.0, 93.15);
        snap.cars[0].team = 0;
        snap.cars[0].pos = Vec3Pod::new(-1500.0, -2500.0, 17.0);
        snap.cars[0].rot_mat = Mat3Pod::identity();
        snap.cars[0].is_on_ground = 1;
        snap.cars[1].team = 1;
        snap.cars[1].pos = Vec3Pod::new(1500.0, 2500.0, 17.0);
        snap.cars[1].rot_mat = Mat3Pod::identity();
        snap.cars[1].is_on_ground = 1;
        grp.push_snapshots(vec![snap]);

        // 50% kickoff, 0% procedural, 50% snapshot
        grp.set_setter_weights(&[0.5, 0.0, 0.5]).unwrap();
        grp.reset_all().unwrap();

        let initial_modes = setter_modes.clone();
        let n_ko = initial_modes
            .iter()
            .filter(|&&m| m == SETTER_KICKOFF as u8)
            .count();
        let n_snap = initial_modes
            .iter()
            .filter(|&&m| m == SETTER_SNAPSHOT as u8)
            .count();
        assert!(n_ko > 0 && n_snap > 0 && n_ko + n_snap == n_arenas);

        // Switch setter weights to 100% procedural BEFORE stepping so any auto-reset changes mode to 1!
        // This proves `setter_modes[a]` on the terminal step preserves the ENDING episode's mode (0 or 2),
        // and only reflects the new mode (1) on the NEXT step!
        grp.set_setter_weights(&[0.0, 1.0, 0.0]).unwrap();

        let step_once = |grp: &mut SimGroup| {
            grp.step_first_half_async().unwrap();
            grp.sync().unwrap();
            grp.step_second_half_async().unwrap();
            grp.sync().unwrap()
        };

        // Steps 1 & 2: nobody expires yet
        for _ in 0..2 {
            step_once(&mut grp);
            assert!(terminals.iter().all(|&t| t == TERMINAL_NOT_TERMINAL));
            assert_eq!(setter_modes, initial_modes);
        }

        // Step 3 (24 ticks = 0.2s): ONLY snapshot arenas truncate, and their setter_modes[a] MUST still be SETTER_SNAPSHOT (2)!
        step_once(&mut grp);
        for a in 0..n_arenas {
            if initial_modes[a] == SETTER_SNAPSHOT as u8 {
                assert_eq!(terminals[2 * a], TERMINAL_TRUNCATED);
                assert_eq!(terminals[2 * a + 1], TERMINAL_TRUNCATED);
                assert_eq!(setter_modes[a], SETTER_SNAPSHOT as u8);
            } else {
                assert_eq!(terminals[2 * a], TERMINAL_NOT_TERMINAL);
                assert_eq!(setter_modes[a], SETTER_KICKOFF as u8);
            }
        }

        // Step 4: previously truncated snapshot arenas are now running SETTER_PROCEDURAL (1)!
        // Kickoff arenas are still running SETTER_KICKOFF (0).
        step_once(&mut grp);
        for a in 0..n_arenas {
            if initial_modes[a] == SETTER_SNAPSHOT as u8 {
                assert_eq!(setter_modes[a], SETTER_PROCEDURAL as u8);
            } else {
                assert_eq!(terminals[2 * a], TERMINAL_NOT_TERMINAL);
                assert_eq!(setter_modes[a], SETTER_KICKOFF as u8);
            }
        }

        // Step 5: kickoff arenas still running
        step_once(&mut grp);
        for a in 0..n_arenas {
            if initial_modes[a] == SETTER_KICKOFF as u8 {
                assert_eq!(terminals[2 * a], TERMINAL_NOT_TERMINAL);
                assert_eq!(setter_modes[a], SETTER_KICKOFF as u8);
            }
        }

        // Step 6 (48 ticks = 0.4s): kickoff arenas truncate (and procedural arenas from step 3 also hit 3 steps = 0.2s!).
        // All kickoff arenas MUST report SETTER_KICKOFF (0) on their terminal step.
        step_once(&mut grp);
        for a in 0..n_arenas {
            if initial_modes[a] == SETTER_KICKOFF as u8 {
                assert_eq!(terminals[2 * a], TERMINAL_TRUNCATED);
                assert_eq!(setter_modes[a], SETTER_KICKOFF as u8);
            }
        }
    }

    #[test]
    fn test_simgroup_asymmetric_1v2_1v3_2v3() {
        let dir = repo_assets_dir();
        for (nb, no) in [(1usize, 2usize), (1, 3), (2, 3), (2, 1)] {
            let n_arenas = 2usize;
            let ppa = nb + no;
            let n_players = n_arenas * ppa;
            let mut cfg = SimConfig::default();
            cfg.num_arenas = n_arenas;
            cfg.team_size = nb;
            cfg.blue_team_size = nb;
            cfg.orange_team_size = no;
            cfg.num_threads = 1;
            cfg.collision_meshes_dir = dir.clone();

            let mut grp = SimGroup::new(cfg, 9001).expect("SimGroup::new asymmetric failed");
            assert_eq!(grp.blue_team_size(), nb);
            assert_eq!(grp.orange_team_size(), no);
            assert_eq!(grp.players_per_arena(), ppa);
            assert_eq!(grp.num_players(), n_players);

            let mut entities = vec![0.0f32; n_players * ENTITY_COUNT * ENTITY_DIM];
            let mut entity_mask = vec![0u8; n_players * ENTITY_COUNT];
            let mut action_mask = vec![0u8; n_players * NUM_ACTIONS_90V2];
            let mut actions = vec![0i32; n_players];
            let mut rewards = vec![0.0f32; n_players * 2];
            let mut terminals = vec![0i8; n_players];
            let mut boot_indices = vec![0i32; n_players];
            let mut boot_entities = vec![0.0f32; n_players * ENTITY_COUNT * ENTITY_DIM];
            let mut boot_entity_mask = vec![0u8; n_players * ENTITY_COUNT];
            let mut setter_modes = vec![0u8; n_arenas];

            let mut ptrs = GroupBufferPointers::default();
            ptrs.set_ptrs(
                entities.as_mut_ptr() as usize,
                entity_mask.as_mut_ptr() as usize,
                action_mask.as_mut_ptr() as usize,
                actions.as_mut_ptr() as usize,
                rewards.as_mut_ptr() as usize,
                terminals.as_mut_ptr() as usize,
                boot_indices.as_mut_ptr() as usize,
                boot_entities.as_mut_ptr() as usize,
                boot_entity_mask.as_mut_ptr() as usize,
                0,
                setter_modes.as_mut_ptr() as usize,
            );
            grp.bind_buffers(ptrs).unwrap();
            grp.set_setter_weights(&[0.5, 0.5, 0.0]).unwrap();
            grp.reset_all().unwrap();

            for a in 0..n_arenas {
                let base = a * ppa;
                for b in 0..nb {
                    let m = &entity_mask[(base + b) * ENTITY_COUNT..(base + b + 1) * ENTITY_COUNT];
                    let tm_cnt: usize = m[2..4].iter().map(|&v| v as usize).sum();
                    let opp_cnt: usize = m[4..7].iter().map(|&v| v as usize).sum();
                    assert_eq!(tm_cnt, nb - 1);
                    assert_eq!(opp_cnt, no);
                }
                for o in 0..no {
                    let m = &entity_mask[(base + nb + o) * ENTITY_COUNT..(base + nb + o + 1) * ENTITY_COUNT];
                    let tm_cnt: usize = m[2..4].iter().map(|&v| v as usize).sum();
                    let opp_cnt: usize = m[4..7].iter().map(|&v| v as usize).sum();
                    assert_eq!(tm_cnt, no - 1);
                    assert_eq!(opp_cnt, nb);
                }
            }

            for _ in 0..4 {
                grp.step_first_half_async().unwrap();
                grp.sync().unwrap();
                grp.step_second_half_async().unwrap();
                grp.sync().unwrap();
                assert!(entities.iter().all(|v| v.is_finite()));
                assert!(rewards.iter().all(|v| v.is_finite()));
            }
        }
    }
}
