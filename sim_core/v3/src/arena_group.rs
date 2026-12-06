use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use rocketsim::{
    Arena, ArenaConfig, ArenaEvent, ArenaMemWeightMode, ArenaStepBuffers, CarBodyConfig,
    CarControls, CarState, GameMode, Team, consts,
};

use crate::action_90v2::{Action90V2, NUM_ACTIONS_90V2};
use crate::obs_entity::{
    ENTITY_COUNT, ENTITY_DIM, PadObsView, build_entity_obs_for_player,
};
use crate::rewards::{
    ArenaRewardState, RewardConfig, TERMINAL_NORMAL, TERMINAL_NOT_TERMINAL, TERMINAL_TRUNCATED,
};
use crate::setters::{DeterministicRng, SetterPool, splitmix64};
use crate::snapshot::{
    ArenaSnapshot, BoostPadSymmetry, MAX_CARS, NUM_BOOST_PADS, apply_snapshot, capture_snapshot,
};

static INIT_MUTEX: Mutex<()> = Mutex::new(());

/// Thread-safe one-time RocketSim collision mesh initialization.
/// Accepts either the parent directory containing `soccar/` (e.g. `assets`) or `assets/soccar` directly.
pub fn init_rocketsim(collision_meshes_dir: &str, silent: bool) -> Result<(), String> {
    let _guard = INIT_MUTEX.lock().unwrap();
    if rocketsim::is_initialized() {
        return Ok(());
    }

    let mut path = Path::new(collision_meshes_dir).to_path_buf();
    if !path.exists() {
        return Err(format!(
            "init_rocketsim: collision mesh path does not exist: {}",
            path.display()
        ));
    }
    if path.file_name().is_some_and(|n| n == "soccar") && path.is_dir() {
        if let Some(parent) = path.parent() {
            path = parent.to_path_buf();
        }
    }
    if !path.join("soccar").exists() {
        return Err(format!(
            "init_rocketsim: expected `soccar/` subdirectory inside: {}",
            path.display()
        ));
    }

    rocketsim::init(&path, silent)
        .map_err(|e| format!("init_rocketsim: failed to initialize RocketSim: {e}"))
}

#[cfg(target_os = "linux")]
fn pin_current_thread_to_core(core_id: usize) {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        if core_id < libc::CPU_SETSIZE as usize {
            libc::CPU_SET(core_id, &mut set);
            libc::pthread_setaffinity_np(
                libc::pthread_self(),
                std::mem::size_of::<libc::cpu_set_t>(),
                &set,
            );
        }
    }
}

#[cfg(target_os = "windows")]
fn pin_current_thread_to_core(core_id: usize) {
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadAffinityMask(h_thread: isize, dw_thread_affinity_mask: usize) -> usize;
    }
    if core_id < 64 {
        unsafe {
            SetThreadAffinityMask(GetCurrentThread(), 1usize << core_id);
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn pin_current_thread_to_core(_core_id: usize) {}

#[derive(Clone, Debug)]
pub struct SimConfig {
    pub num_arenas: usize,
    pub team_size: usize,
    pub num_threads: usize,
    pub tick_skip: usize,
    pub action_delay: usize,
    pub no_touch_seconds: f32,
    pub max_episode_seconds: f32,
    pub reward: RewardConfig,
    pub collision_meshes_dir: String,
    pub pin_threads: bool,
    pub thread_affinity_offset: usize,
    pub light_mem_weight: bool,
    pub use_direct_controls: bool,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            num_arenas: 256,
            team_size: 1,
            num_threads: 0,
            tick_skip: 8,
            action_delay: 7,
            no_touch_seconds: 10.0,
            max_episode_seconds: 120.0,
            reward: RewardConfig::default(),
            collision_meshes_dir: "assets".to_string(),
            pin_threads: false,
            thread_affinity_offset: 0,
            light_mem_weight: true,
            use_direct_controls: false,
        }
    }
}

/// Raw pointers to pinned CPU tensors owned by Python.
#[derive(Clone, Copy, Debug, Default)]
pub struct GroupBufferPointers {
    pub entities: usize,
    pub entity_mask: usize,
    pub action_mask: usize,
    pub actions: usize,
    pub controls: usize,
    pub rewards: usize,
    pub terminals: usize,
    pub boot_indices: usize,
    pub boot_entities: usize,
    pub boot_entity_mask: usize,
}

impl GroupBufferPointers {
    pub fn set_ptrs(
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
    ) {
        self.entities = entities;
        self.entity_mask = entity_mask;
        self.action_mask = action_mask;
        self.actions = actions;
        self.rewards = rewards;
        self.terminals = terminals;
        self.boot_indices = boot_indices;
        self.boot_entities = boot_entities;
        self.boot_entity_mask = boot_entity_mask;
        self.controls = controls;
    }

    pub const fn is_complete(&self) -> bool {
        self.entities != 0
            && self.entity_mask != 0
            && self.action_mask != 0
            && (self.actions != 0 || self.controls != 0)
            && self.rewards != 0
            && self.terminals != 0
            && self.boot_indices != 0
            && self.boot_entities != 0
            && self.boot_entity_mask != 0
    }
}

struct ArenaSlot {
    arena: Arena,
    step_buffers: ArenaStepBuffers,
    ordered_car_idxs: [usize; MAX_CARS],
    car_teams: [Team; MAX_CARS],
    car_actually_jumped: [bool; MAX_CARS],
    car_jump_times: [f32; MAX_CARS],
    car_flip_times: [f32; MAX_CARS],
    car_was_flipping: [bool; MAX_CARS],
    touched_step: [bool; MAX_CARS],
    rng: DeterministicRng,
    logical_tick_count: u64,
    no_touch_ticks: usize,
    episode_ticks: usize,
    reward_state: ArenaRewardState,
}

impl ArenaSlot {
    fn step_one_tick(&mut self, players_per_arena: usize) {
        let events = self.arena.step_tick_with_buffers(&mut self.step_buffers);
        for ev in events {
            if let ArenaEvent::CarHitBall(hit) = ev {
                if let Some(slot_i) = self.ordered_car_idxs[..players_per_arena]
                    .iter()
                    .position(|&id| id == hit.car_idx)
                {
                    self.touched_step[slot_i] = true;
                }
            }
        }
        self.logical_tick_count += 1;

        for slot_i in 0..players_per_arena {
            let cs = self.arena.get_car_state(self.ordered_car_idxs[slot_i]);

            // Track genuine jumps cleanly (ceiling drops / flip resets that trigger an air flip
            // set `has_jumped = true` internally in RocketSim v3 without ever setting `is_jumping`,
            // whereas v2 / RLBot v5 keep `has_jumped = false, jump_time = 0` until an actual jump).
            if cs.is_jumping {
                self.car_actually_jumped[slot_i] = true;
            } else if !cs.has_jumped {
                self.car_actually_jumped[slot_i] = false;
            }

            if !cs.is_jumping && !self.car_actually_jumped[slot_i] {
                self.car_jump_times[slot_i] = 0.0;
            } else {
                self.car_jump_times[slot_i] += consts::TICK_TIME;
            }

            // Replicate v2 RocketSim::Car::Update flip_time semantics (0 when grounded/unflipped;
            // TICK_TIME on flip rising edge; increments through 0.65s+ while flipping or has_flipped in air).
            if cs.is_flipping {
                if !self.car_was_flipping[slot_i] {
                    self.car_flip_times[slot_i] = consts::TICK_TIME;
                } else {
                    self.car_flip_times[slot_i] += consts::TICK_TIME;
                }
            } else if cs.has_flipped && !cs.is_on_ground() {
                self.car_flip_times[slot_i] += consts::TICK_TIME;
            } else {
                self.car_flip_times[slot_i] = 0.0;
            }
            self.car_was_flipping[slot_i] = cs.is_flipping;
        }
    }

    fn write_obs_and_masks(
        &self,
        arena_idx: usize,
        players_per_arena: usize,
        pad_sym: &BoostPadSymmetry,
        buffers: &GroupBufferPointers,
    ) {
        let car_states: [&CarState; MAX_CARS] = std::array::from_fn(|i| {
            let idx = if i < players_per_arena { i } else { 0 };
            self.arena.get_car_state(self.ordered_car_idxs[idx])
        });
        let ball_state = self.arena.get_ball_state();
        let pad_views: [PadObsView; NUM_BOOST_PADS] = std::array::from_fn(|k| {
            let ps = self.arena.get_boost_pad_state(pad_sym.canon_to_v3[k]);
            PadObsView {
                is_active: ps.is_active(),
                cooldown: ps.cooldown,
            }
        });

        let action_parser = Action90V2::instance();
        let base_p = arena_idx * players_per_arena;
        let ent_stride = ENTITY_COUNT * ENTITY_DIM;

        for i in 0..players_per_arena {
            let p = base_p + i;
            let ent_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    (buffers.entities as *mut f32).add(p * ent_stride),
                    ent_stride,
                )
            };
            let mask_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    (buffers.entity_mask as *mut u8).add(p * ENTITY_COUNT),
                    ENTITY_COUNT,
                )
            };
            let act_mask_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    (buffers.action_mask as *mut u8).add(p * NUM_ACTIONS_90V2),
                    NUM_ACTIONS_90V2,
                )
            };

            build_entity_obs_for_player(
                i,
                players_per_arena,
                &car_states[..players_per_arena],
                &self.car_teams[..players_per_arena],
                &self.car_actually_jumped[..players_per_arena],
                &self.car_jump_times[..players_per_arena],
                &self.car_flip_times[..players_per_arena],
                ball_state,
                &pad_views,
                pad_sym,
                ent_slice,
                mask_slice,
            );
            action_parser.write_action_mask(car_states[i], act_mask_slice);
        }
    }
}

struct WorkerBootScratch {
    indices: Vec<i32>,
    entities: Vec<f32>,
    entity_mask: Vec<u8>,
    count: usize,
}

impl WorkerBootScratch {
    fn new(max_players: usize) -> Self {
        Self {
            indices: vec![0; max_players],
            entities: vec![0.0; max_players * ENTITY_COUNT * ENTITY_DIM],
            entity_mask: vec![0; max_players * ENTITY_COUNT],
            count: 0,
        }
    }
}

struct WorkerState {
    worker_id: usize,
    start_arena: usize,
    end_arena: usize,
    arenas: Vec<ArenaSlot>,
    boot: WorkerBootScratch,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum JobKind {
    None,
    ResetAll,
    RestoreSnapshots,
    FirstHalf,
    SecondHalf,
}

struct WorkSignal {
    epoch: u64,
    job: JobKind,
    stop: bool,
    buffers: GroupBufferPointers,
}

struct SharedControl {
    work_mutex: Mutex<WorkSignal>,
    work_cv: Condvar,
    done_mutex: Mutex<()>,
    done_cv: Condvar,
    remaining_workers: AtomicUsize,
    step_counter: AtomicU64,
    stop_flag: AtomicBool,
    has_worker_error: AtomicBool,
    worker_error: Mutex<Option<String>>,
    config: SimConfig,
    players_per_arena: usize,
    max_no_touch_ticks: usize,
    max_episode_ticks: usize,
    setter_pool: Arc<SetterPool>,
    restore_snapshots: Mutex<Arc<Vec<ArenaSnapshot>>>,
    pad_sym: Arc<BoostPadSymmetry>,
}

pub struct SimGroup {
    config: SimConfig,
    players_per_arena: usize,
    num_players: usize,
    num_threads: usize,
    buffers: GroupBufferPointers,
    worker_bounds: Vec<(usize, usize)>,
    workers: Vec<Arc<Mutex<WorkerState>>>,
    threads: Vec<JoinHandle<()>>,
    shared: Arc<SharedControl>,
    last_dispatched_job: JobKind,
    job_in_flight: bool,
    dispatched_on_workers: bool,
}

impl SimGroup {
    pub fn new(config: SimConfig, base_seed: u64) -> Result<Self, String> {
        if config.num_arenas == 0 {
            return Err("SimConfig.num_arenas must be > 0".into());
        }
        if config.team_size < 1 || config.team_size > 3 {
            return Err("SimConfig.team_size must be 1, 2, or 3".into());
        }
        if config.tick_skip == 0 {
            return Err("SimConfig.tick_skip must be > 0".into());
        }
        if config.action_delay > config.tick_skip {
            return Err("SimConfig.action_delay must satisfy 0 <= action_delay <= tick_skip".into());
        }

        if !config.collision_meshes_dir.is_empty() {
            init_rocketsim(&config.collision_meshes_dir, true)?;
        } else if !rocketsim::is_initialized() {
            return Err(
                "SimGroup: RocketSim not initialized and collision_meshes_dir is empty".into(),
            );
        }

        let players_per_arena = 2 * config.team_size;
        let num_players = config.num_arenas * players_per_arena;
        let max_no_touch_ticks = if config.no_touch_seconds > 0.0 {
            (config.no_touch_seconds * 120.0).round() as usize
        } else {
            0
        };
        let max_episode_ticks = if config.max_episode_seconds > 0.0 {
            (config.max_episode_seconds * 120.0).round() as usize
        } else {
            0
        };

        let hw = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let desired_threads = if config.num_threads > 0 {
            config.num_threads
        } else {
            (hw / 2).max(1)
        };
        let num_threads = desired_threads.clamp(1, config.num_arenas);

        let _ = Action90V2::instance();
        let pad_sym = Arc::new(BoostPadSymmetry::default_soccar().clone());
        let setter_pool = Arc::new(SetterPool::default());

        let base_chunk = config.num_arenas / num_threads;
        let rem = config.num_arenas % num_threads;
        let mut cursor = 0usize;
        let mut worker_bounds = Vec::with_capacity(num_threads);
        let mut workers = Vec::with_capacity(num_threads);
        for w in 0..num_threads {
            let count = base_chunk + usize::from(w < rem);
            let start_a = cursor;
            let end_a = cursor + count;
            cursor = end_a;
            worker_bounds.push((start_a, end_a));
            workers.push(Arc::new(Mutex::new(WorkerState {
                worker_id: w,
                start_arena: start_a,
                end_arena: end_a,
                arenas: Vec::with_capacity(count),
                boot: WorkerBootScratch::new(count * players_per_arena),
            })));
        }

        let shared = Arc::new(SharedControl {
            work_mutex: Mutex::new(WorkSignal {
                epoch: 0,
                job: JobKind::None,
                stop: false,
                buffers: GroupBufferPointers::default(),
            }),
            work_cv: Condvar::new(),
            done_mutex: Mutex::new(()),
            done_cv: Condvar::new(),
            remaining_workers: AtomicUsize::new(num_threads),
            step_counter: AtomicU64::new(0),
            stop_flag: AtomicBool::new(false),
            has_worker_error: AtomicBool::new(false),
            worker_error: Mutex::new(None),
            config: config.clone(),
            players_per_arena,
            max_no_touch_ticks,
            max_episode_ticks,
            setter_pool,
            restore_snapshots: Mutex::new(Arc::new(Vec::new())),
            pad_sym,
        });

        // Spawn persistent worker threads; each thread builds its own Arena chunk on its own core
        // (NUMA first-touch locality matching v2 CREATE job).
        let mut threads = Vec::with_capacity(num_threads);
        for w in 0..num_threads {
            let worker_arc = Arc::clone(&workers[w]);
            let shared_arc = Arc::clone(&shared);
            threads.push(std::thread::spawn(move || {
                Self::worker_main(worker_arc, shared_arc, base_seed);
            }));
        }

        // Wait for worker CREATE phase completion.
        let mut grp = Self {
            config,
            players_per_arena,
            num_players,
            num_threads,
            buffers: GroupBufferPointers::default(),
            worker_bounds,
            workers,
            threads,
            shared,
            last_dispatched_job: JobKind::None,
            job_in_flight: true,
            dispatched_on_workers: true,
        };
        grp.wait_job()?;
        Ok(grp)
    }

    fn worker_main(worker_arc: Arc<Mutex<WorkerState>>, shared: Arc<SharedControl>, base_seed: u64) {
        let create_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut ws = worker_arc.lock().unwrap();
            if shared.config.pin_threads {
                pin_current_thread_to_core(shared.config.thread_affinity_offset + ws.worker_id);
            }
            let start_a = ws.start_arena;
            let end_a = ws.end_arena;
            let mem_mode = if shared.config.light_mem_weight {
                ArenaMemWeightMode::Light
            } else {
                ArenaMemWeightMode::Balanced
            };
            for a in start_a..end_a {
                let arena_seed =
                    splitmix64(base_seed ^ ((a as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
                let rng = DeterministicRng::new(arena_seed);
                let mut arena_cfg = ArenaConfig::new(GameMode::Soccar)
                    .with_mem_weight_mode(mem_mode)
                    .with_rng_seed(splitmix64(arena_seed ^ 0x4352_4541_5445));
                arena_cfg.no_ball_rot = false;
                let mut arena = Arena::try_new_with_config(arena_cfg)
                    .expect("SimGroup: Arena::try_new_with_config failed");

                let mut ordered_car_idxs = [0usize; MAX_CARS];
                let mut car_teams = [Team::Blue; MAX_CARS];
                for i in 0..shared.config.team_size {
                    ordered_car_idxs[i] = arena.add_car(Team::Blue, CarBodyConfig::OCTANE);
                    car_teams[i] = Team::Blue;
                }
                for i in 0..shared.config.team_size {
                    ordered_car_idxs[shared.config.team_size + i] =
                        arena.add_car(Team::Orange, CarBodyConfig::OCTANE);
                    car_teams[shared.config.team_size + i] = Team::Orange;
                }

                ws.arenas.push(ArenaSlot {
                    arena,
                    step_buffers: ArenaStepBuffers::new(),
                    ordered_car_idxs,
                    car_teams,
                    car_actually_jumped: [false; MAX_CARS],
                    car_jump_times: [0.0; MAX_CARS],
                    car_flip_times: [0.0; MAX_CARS],
                    car_was_flipping: [false; MAX_CARS],
                    touched_step: [false; MAX_CARS],
                    rng,
                    logical_tick_count: 0,
                    no_touch_ticks: 0,
                    episode_ticks: 0,
                    reward_state: ArenaRewardState::default(),
                });
            }
        }));
        if let Err(payload) = create_res {
            Self::record_worker_panic(&shared, payload);
        }
        Self::signal_worker_done(&shared);

        let mut seen_epoch = 0u64;
        loop {
            let (job, buffers) = {
                let mut guard = shared.work_mutex.lock().unwrap();
                while guard.epoch == seen_epoch && !guard.stop {
                    guard = shared.work_cv.wait(guard).unwrap();
                }
                if guard.stop {
                    return;
                }
                seen_epoch = guard.epoch;
                (guard.job, guard.buffers)
            };

            let step_counter = shared.step_counter.load(Ordering::Acquire);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut ws = worker_arc.lock().unwrap();
                match job {
                    JobKind::ResetAll => Self::run_reset_chunk(&mut ws, &shared, &buffers),
                    JobKind::RestoreSnapshots => {
                        Self::run_restore_chunk(&mut ws, &shared, &buffers)
                    }
                    JobKind::FirstHalf => Self::run_first_half_chunk(&mut ws, &shared),
                    JobKind::SecondHalf => {
                        Self::run_second_half_chunk(&mut ws, &shared, &buffers, step_counter)
                    }
                    JobKind::None => Ok(()),
                }
            }));

            match res {
                Ok(Ok(())) => {}
                Ok(Err(msg)) => {
                    let mut err = shared.worker_error.lock().unwrap();
                    if err.is_none() {
                        *err = Some(msg);
                    }
                    shared.has_worker_error.store(true, Ordering::Release);
                }
                Err(payload) => Self::record_worker_panic(&shared, payload),
            }

            Self::signal_worker_done(&shared);
        }
    }

    fn record_worker_panic(shared: &SharedControl, payload: Box<dyn std::any::Any + Send>) {
        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = payload.downcast_ref::<String>() {
            s.clone()
        } else {
            "SimGroup worker panicked".to_string()
        };
        let mut err = shared.worker_error.lock().unwrap();
        if err.is_none() {
            *err = Some(msg);
        }
        shared.has_worker_error.store(true, Ordering::Release);
    }

    fn signal_worker_done(shared: &SharedControl) {
        if shared.remaining_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _guard = shared.done_mutex.lock().unwrap();
            shared.done_cv.notify_one();
        }
    }

    fn reset_single_arena(
        slot: &mut ArenaSlot,
        global_arena_idx: usize,
        shared: &SharedControl,
        buffers: &GroupBufferPointers,
    ) {
        let p_per = shared.players_per_arena;
        let tick = shared.setter_pool.reset_arena(
            &mut slot.arena,
            &slot.ordered_car_idxs[..p_per],
            shared.config.team_size,
            &mut slot.car_actually_jumped[..p_per],
            &mut slot.car_jump_times[..p_per],
            &mut slot.car_flip_times[..p_per],
            &mut slot.car_was_flipping[..p_per],
            &shared.pad_sym,
            &mut slot.rng,
        );
        slot.logical_tick_count = tick;
        slot.no_touch_ticks = 0;
        slot.episode_ticks = 0;
        slot.touched_step.fill(false);

        let car_states: [&CarState; MAX_CARS] = std::array::from_fn(|i| {
            let idx = if i < p_per { i } else { 0 };
            slot.arena.get_car_state(slot.ordered_car_idxs[idx])
        });
        let ball_state = slot.arena.get_ball_state();
        slot.reward_state.reset(
            p_per,
            &car_states[..p_per],
            &slot.car_teams[..p_per],
            ball_state,
            &shared.config.reward,
        );
        slot.write_obs_and_masks(global_arena_idx, p_per, &shared.pad_sym, buffers);
    }

    fn run_reset_chunk(
        ws: &mut WorkerState,
        shared: &SharedControl,
        buffers: &GroupBufferPointers,
    ) -> Result<(), String> {
        let start_a = ws.start_arena;
        for (local_i, slot) in ws.arenas.iter_mut().enumerate() {
            Self::reset_single_arena(slot, start_a + local_i, shared, buffers);
        }
        Ok(())
    }

    fn run_restore_chunk(
        ws: &mut WorkerState,
        shared: &SharedControl,
        buffers: &GroupBufferPointers,
    ) -> Result<(), String> {
        let snaps = Arc::clone(&*shared.restore_snapshots.lock().unwrap());
        let p_per = shared.players_per_arena;
        let start_a = ws.start_arena;
        for (local_i, slot) in ws.arenas.iter_mut().enumerate() {
            let global_a = start_a + local_i;
            let snap = &snaps[global_a];
            apply_snapshot(
                &mut slot.arena,
                &slot.ordered_car_idxs[..p_per],
                &mut slot.car_actually_jumped[..p_per],
                &mut slot.car_jump_times[..p_per],
                &mut slot.car_flip_times[..p_per],
                &mut slot.car_was_flipping[..p_per],
                &shared.pad_sym,
                snap,
            )?;
            slot.logical_tick_count = snap.tick_count;
            slot.no_touch_ticks = 0;
            slot.episode_ticks = 0;
            slot.touched_step.fill(false);

            let car_states: [&CarState; MAX_CARS] = std::array::from_fn(|i| {
                let idx = if i < p_per { i } else { 0 };
                slot.arena.get_car_state(slot.ordered_car_idxs[idx])
            });
            let ball_state = slot.arena.get_ball_state();
            slot.reward_state.reset(
                p_per,
                &car_states[..p_per],
                &slot.car_teams[..p_per],
                ball_state,
                &shared.config.reward,
            );
            slot.write_obs_and_masks(global_a, p_per, &shared.pad_sym, buffers);
        }
        Ok(())
    }

    fn run_first_half_chunk(ws: &mut WorkerState, shared: &SharedControl) -> Result<(), String> {
        let delay = shared.config.action_delay;
        let p_per = shared.players_per_arena;
        for slot in &mut ws.arenas {
            slot.touched_step.fill(false);
            for _ in 0..delay {
                slot.step_one_tick(p_per);
            }
        }
        Ok(())
    }

    fn run_second_half_chunk(
        ws: &mut WorkerState,
        shared: &SharedControl,
        buffers: &GroupBufferPointers,
        _step_counter: u64,
    ) -> Result<(), String> {
        let p_per = shared.players_per_arena;
        let rem_ticks = shared.config.tick_skip - shared.config.action_delay;
        let action_parser = Action90V2::instance();
        let start_a = ws.start_arena;
        let ent_stride = ENTITY_COUNT * ENTITY_DIM;

        ws.boot.count = 0;

        for local_i in 0..ws.arenas.len() {
            let a = start_a + local_i;
            let base_p = a * p_per;
            let slot = &mut ws.arenas[local_i];

            if shared.config.action_delay == 0 {
                slot.touched_step.fill(false);
            }

            for i in 0..p_per {
                let controls = if shared.config.use_direct_controls {
                    if buffers.controls == 0 {
                        return Err(
                            "SimGroup: use_direct_controls=true requires controls buffer".into(),
                        );
                    }
                    let c = unsafe {
                        std::slice::from_raw_parts(
                            (buffers.controls as *const f32).add((base_p + i) * 8),
                            8,
                        )
                    };
                    CarControls {
                        throttle: c[0].clamp(-1.0, 1.0),
                        steer: c[1].clamp(-1.0, 1.0),
                        pitch: c[2].clamp(-1.0, 1.0),
                        yaw: c[3].clamp(-1.0, 1.0),
                        roll: c[4].clamp(-1.0, 1.0),
                        jump: c[5] > 0.5,
                        boost: c[6] > 0.5,
                        handbrake: c[7] > 0.5,
                    }
                } else {
                    let act_idx = unsafe { *(buffers.actions as *const i32).add(base_p + i) };
                    if act_idx < 0 || (act_idx as usize) >= NUM_ACTIONS_90V2 {
                        return Err(format!(
                            "SimGroup: action index {act_idx} out of [0, 90) range"
                        ));
                    }
                    action_parser.to_controls(act_idx as usize)
                };
                slot.arena
                    .set_car_controls(slot.ordered_car_idxs[i], controls);
            }

            for _ in 0..rem_ticks {
                slot.step_one_tick(p_per);
            }

            let any_touch = slot.touched_step[..p_per].iter().any(|&t| t);
            slot.episode_ticks += shared.config.tick_skip;
            slot.no_touch_ticks = if any_touch {
                0
            } else {
                slot.no_touch_ticks + shared.config.tick_skip
            };

            let goal_scored = slot.arena.is_ball_scored();
            let term = if goal_scored {
                TERMINAL_NORMAL
            } else if (shared.max_no_touch_ticks > 0
                && slot.no_touch_ticks >= shared.max_no_touch_ticks)
                || (shared.max_episode_ticks > 0 && slot.episode_ticks >= shared.max_episode_ticks)
            {
                TERMINAL_TRUNCATED
            } else {
                TERMINAL_NOT_TERMINAL
            };

            {
                let car_states: [&CarState; MAX_CARS] = std::array::from_fn(|i| {
                    let idx = if i < p_per { i } else { 0 };
                    slot.arena.get_car_state(slot.ordered_car_idxs[idx])
                });
                let ball_state = slot.arena.get_ball_state();
                let pad_views: [PadObsView; NUM_BOOST_PADS] = std::array::from_fn(|k| {
                    let ps = slot.arena.get_boost_pad_state(shared.pad_sym.canon_to_v3[k]);
                    PadObsView {
                        is_active: ps.is_active(),
                        cooldown: ps.cooldown,
                    }
                });

                let rew_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        (buffers.rewards as *mut f32).add(base_p * 2),
                        p_per * 2,
                    )
                };
                slot.reward_state.compute(
                    p_per,
                    &car_states[..p_per],
                    &slot.car_teams[..p_per],
                    &slot.touched_step[..p_per],
                    ball_state,
                    goal_scored,
                    term,
                    &shared.config.reward,
                    rew_slice,
                );

                let term_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        (buffers.terminals as *mut i8).add(base_p),
                        p_per,
                    )
                };
                term_slice.fill(term);

                if term == TERMINAL_TRUNCATED {
                    for i in 0..p_per {
                        let b_idx = ws.boot.count;
                        ws.boot.count += 1;
                        ws.boot.indices[b_idx] = (base_p + i) as i32;
                        build_entity_obs_for_player(
                            i,
                            p_per,
                            &car_states[..p_per],
                            &slot.car_teams[..p_per],
                            &slot.car_actually_jumped[..p_per],
                            &slot.car_jump_times[..p_per],
                            &slot.car_flip_times[..p_per],
                            ball_state,
                            &pad_views,
                            &shared.pad_sym,
                            &mut ws.boot.entities[b_idx * ent_stride..(b_idx + 1) * ent_stride],
                            &mut ws.boot.entity_mask
                                [b_idx * ENTITY_COUNT..(b_idx + 1) * ENTITY_COUNT],
                        );
                    }
                }
            }

            if term != TERMINAL_NOT_TERMINAL {
                Self::reset_single_arena(slot, a, shared, buffers);
            } else {
                slot.write_obs_and_masks(a, p_per, &shared.pad_sym, buffers);
            }
        }
        Ok(())
    }

    fn dispatch_job(&mut self, job: JobKind) {
        if self.shared.has_worker_error.swap(false, Ordering::Acquire) {
            *self.shared.worker_error.lock().unwrap() = None;
        }
        self.shared
            .remaining_workers
            .store(self.num_threads, Ordering::Release);
        if job == JobKind::FirstHalf {
            self.shared.step_counter.fetch_add(1, Ordering::AcqRel);
        }
        self.last_dispatched_job = job;
        self.job_in_flight = true;
        self.dispatched_on_workers = true;

        {
            let mut guard = self.shared.work_mutex.lock().unwrap();
            guard.job = job;
            guard.buffers = self.buffers;
            guard.epoch += 1;
        }
        self.shared.work_cv.notify_all();
    }

    fn wait_job(&mut self) -> Result<(), String> {
        if !self.job_in_flight {
            return Ok(());
        }
        if !self.dispatched_on_workers {
            self.job_in_flight = false;
            return Ok(());
        }

        for _ in 0..256 {
            if self.shared.remaining_workers.load(Ordering::Acquire) == 0 {
                break;
            }
            std::hint::spin_loop();
        }
        for _ in 0..64 {
            if self.shared.remaining_workers.load(Ordering::Acquire) == 0 {
                break;
            }
            std::thread::yield_now();
        }
        if self.shared.remaining_workers.load(Ordering::Acquire) != 0 {
            let mut guard = self.shared.done_mutex.lock().unwrap();
            while self.shared.remaining_workers.load(Ordering::Acquire) != 0 {
                guard = self.shared.done_cv.wait(guard).unwrap();
            }
        }
        self.job_in_flight = false;
        self.dispatched_on_workers = false;

        if self.shared.has_worker_error.swap(false, Ordering::AcqRel) {
            if let Some(msg) = self.shared.worker_error.lock().unwrap().take() {
                return Err(msg);
            }
        }
        Ok(())
    }

    pub fn bind_buffers(&mut self, ptrs: GroupBufferPointers) -> Result<(), String> {
        if self.job_in_flight {
            return Err("SimGroup::bind_buffers cannot be called while async step is in flight".into());
        }
        if !ptrs.is_complete() {
            return Err("SimGroup::bind_buffers received null pointer(s)".into());
        }
        self.buffers = ptrs;
        Ok(())
    }

    pub fn reset_all(&mut self) -> Result<(), String> {
        if !self.buffers.is_complete() {
            return Err("SimGroup::reset_all called before bind_buffers".into());
        }
        if self.job_in_flight {
            return Err("SimGroup::reset_all called while async step is in flight".into());
        }
        unsafe {
            std::ptr::write_bytes(self.buffers.rewards as *mut f32, 0, self.num_players * 2);
            std::ptr::write_bytes(self.buffers.terminals as *mut i8, 0, self.num_players);
        }
        self.dispatch_job(JobKind::ResetAll);
        self.wait_job()
    }

    /// Deterministically restore exact per-arena `ArenaSnapshot`s across all arenas (no mirror/swap).
    pub fn restore_snapshots(&mut self, snapshots: Vec<ArenaSnapshot>) -> Result<(), String> {
        if !self.buffers.is_complete() {
            return Err("SimGroup::restore_snapshots called before bind_buffers".into());
        }
        if self.job_in_flight {
            return Err("SimGroup::restore_snapshots called while async step is in flight".into());
        }
        if snapshots.len() != self.config.num_arenas {
            return Err(format!(
                "SimGroup::restore_snapshots expects {} snapshots, got {}",
                self.config.num_arenas,
                snapshots.len()
            ));
        }
        for (i, snap) in snapshots.iter().enumerate() {
            if usize::from(snap.num_blue) != self.config.team_size
                || usize::from(snap.num_orange) != self.config.team_size
            {
                return Err(format!(
                    "SimGroup::restore_snapshots: snapshot[{i}] lineup ({}v{}) mismatch with team_size={}",
                    snap.num_blue, snap.num_orange, self.config.team_size
                ));
            }
        }
        unsafe {
            std::ptr::write_bytes(self.buffers.rewards as *mut f32, 0, self.num_players * 2);
            std::ptr::write_bytes(self.buffers.terminals as *mut i8, 0, self.num_players);
        }
        {
            let mut guard = self.shared.restore_snapshots.lock().unwrap();
            *guard = Arc::new(snapshots);
        }
        self.dispatch_job(JobKind::RestoreSnapshots);
        self.wait_job()
    }

    pub fn step_first_half_async(&mut self) -> Result<(), String> {
        if !self.buffers.is_complete() {
            return Err("SimGroup::step_first_half_async called before bind_buffers".into());
        }
        if self.job_in_flight {
            return Err(
                "SimGroup::step_first_half_async called while async step is already in flight".into(),
            );
        }
        if self.config.action_delay == 0 {
            self.last_dispatched_job = JobKind::FirstHalf;
            self.job_in_flight = true;
            self.dispatched_on_workers = false;
            return Ok(());
        }
        self.dispatch_job(JobKind::FirstHalf);
        Ok(())
    }

    pub fn step_second_half_async(&mut self) -> Result<(), String> {
        if !self.buffers.is_complete() {
            return Err("SimGroup::step_second_half_async called before bind_buffers".into());
        }
        if self.job_in_flight {
            return Err(
                "SimGroup::step_second_half_async called while async step is already in flight"
                    .into(),
            );
        }
        self.dispatch_job(JobKind::SecondHalf);
        Ok(())
    }

    pub fn sync(&mut self) -> Result<usize, String> {
        if !self.job_in_flight {
            return Ok(0);
        }
        let finished = self.last_dispatched_job;
        self.wait_job()?;
        if finished != JobKind::SecondHalf {
            return Ok(0);
        }

        let ent_stride = ENTITY_COUNT * ENTITY_DIM;
        let mut total_boot = 0usize;
        for worker_arc in &self.workers {
            let ws = worker_arc.lock().unwrap();
            let count = ws.boot.count;
            if count == 0 {
                continue;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    ws.boot.indices.as_ptr(),
                    (self.buffers.boot_indices as *mut i32).add(total_boot),
                    count,
                );
                std::ptr::copy_nonoverlapping(
                    ws.boot.entities.as_ptr(),
                    (self.buffers.boot_entities as *mut f32).add(total_boot * ent_stride),
                    count * ent_stride,
                );
                std::ptr::copy_nonoverlapping(
                    ws.boot.entity_mask.as_ptr(),
                    (self.buffers.boot_entity_mask as *mut u8).add(total_boot * ENTITY_COUNT),
                    count * ENTITY_COUNT,
                );
            }
            total_boot += count;
        }
        Ok(total_boot)
    }

    pub fn set_setter_weights(&self, weights: &[f32]) -> Result<(), String> {
        self.shared.setter_pool.set_weights(weights)
    }

    pub fn push_snapshots(&self, snapshots: Vec<ArenaSnapshot>) {
        self.shared.setter_pool.push_snapshots(snapshots);
    }

    pub fn capture_snapshot(&self, arena_idx: usize) -> Result<ArenaSnapshot, String> {
        if self.job_in_flight {
            return Err("SimGroup::capture_snapshot called while async step is in flight".into());
        }
        if arena_idx >= self.config.num_arenas {
            return Err("SimGroup::capture_snapshot: arena_idx out of range".into());
        }
        for (w, &(start_a, end_a)) in self.worker_bounds.iter().enumerate() {
            if arena_idx >= start_a && arena_idx < end_a {
                let ws = self.workers[w].lock().unwrap();
                let slot = &ws.arenas[arena_idx - start_a];
                return Ok(capture_snapshot(
                    &slot.arena,
                    &slot.ordered_car_idxs[..self.players_per_arena],
                    slot.logical_tick_count,
                    &slot.car_actually_jumped[..self.players_per_arena],
                    &slot.car_jump_times[..self.players_per_arena],
                    &slot.car_flip_times[..self.players_per_arena],
                    &self.shared.pad_sym,
                ));
            }
        }
        unreachable!()
    }

    pub fn pad_symmetry(&self) -> &BoostPadSymmetry {
        &self.shared.pad_sym
    }

    pub const fn num_arenas(&self) -> usize {
        self.config.num_arenas
    }
    pub const fn team_size(&self) -> usize {
        self.config.team_size
    }
    pub const fn players_per_arena(&self) -> usize {
        self.players_per_arena
    }
    pub const fn num_players(&self) -> usize {
        self.num_players
    }
    pub const fn num_threads(&self) -> usize {
        self.num_threads
    }
}

impl Drop for SimGroup {
    fn drop(&mut self) {
        if self.job_in_flight {
            let _ = self.wait_job();
        }
        self.shared.stop_flag.store(true, Ordering::Release);
        {
            let mut guard = self.shared.work_mutex.lock().unwrap();
            guard.stop = true;
            guard.epoch += 1;
        }
        self.shared.work_cv.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
