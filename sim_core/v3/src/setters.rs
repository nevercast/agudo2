use std::sync::{Arc, RwLock};

use rocketsim::{
    Arena, BallState, BoostPadState, CarControls, CarCore, CarState, GameMode, PhysState, Vec3A,
    consts,
};

use crate::snapshot::{
    ArenaSnapshot, BoostPadSymmetry, NUM_BOOST_PADS, apply_snapshot, mirror_snapshot_left_right,
    rotator_to_rotmat, swap_snapshot_teams,
};

pub const SETTER_KICKOFF: usize = 0;
pub const SETTER_PROCEDURAL: usize = 1;
pub const SETTER_SNAPSHOT: usize = 2;
pub const NUM_SETTER_MODES: usize = 3;

#[inline]
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[derive(Clone, Debug)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        splitmix64(self.state)
    }

    #[inline]
    pub fn uniform_01(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }

    #[inline]
    pub fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (self.uniform_01() as f32) * (hi - lo)
    }
}

pub struct SetterPool {
    inner: RwLock<SetterPoolData>,
}

struct SetterPoolData {
    weights: [f32; NUM_SETTER_MODES],
    snapshots: Arc<Vec<ArenaSnapshot>>,
}

impl Default for SetterPool {
    fn default() -> Self {
        Self {
            inner: RwLock::new(SetterPoolData {
                weights: [1.0, 0.0, 0.0],
                snapshots: Arc::new(Vec::new()),
            }),
        }
    }
}

impl SetterPool {
    pub fn set_weights(&self, weights: &[f32]) -> Result<(), String> {
        if weights.len() != NUM_SETTER_MODES {
            return Err("set_setter_weights expects 3 floats: [kickoff, procedural, snapshot]".into());
        }
        let mut total = 0.0f32;
        for &w in weights {
            if !w.is_finite() || w < 0.0 {
                return Err("setter weights must be finite and non-negative".into());
            }
            total += w;
        }
        if total <= 0.0 {
            return Err("setter weights must sum to > 0".into());
        }
        let mut guard = self.inner.write().unwrap();
        for i in 0..NUM_SETTER_MODES {
            guard.weights[i] = weights[i] / total;
        }
        Ok(())
    }

    pub fn get_weights(&self) -> [f32; NUM_SETTER_MODES] {
        self.inner.read().unwrap().weights
    }

    pub fn push_snapshots(&self, snapshots: Vec<ArenaSnapshot>) {
        let arc = Arc::new(snapshots);
        self.inner.write().unwrap().snapshots = arc;
    }

    pub fn clear_snapshots(&self) {
        self.inner.write().unwrap().snapshots = Arc::new(Vec::new());
    }

    pub fn snapshot_count(&self) -> usize {
        self.inner.read().unwrap().snapshots.len()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_kickoff(
        arena: &mut Arena,
        ordered_car_idxs: &[usize],
        num_blue: usize,
        num_orange: usize,
        car_actually_jumped: &mut [bool],
        car_jump_times: &mut [f32],
        car_flip_times: &mut [f32],
        car_was_flipping: &mut [bool],
        rng: &mut DeterministicRng,
    ) -> u64 {
        arena.clear_persistent_manifolds();

        let locs = consts::car::spawn::get_kickoff_spawn_locations(GameMode::Soccar);
        let mut order = [0usize, 1, 2, 3, 4];
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() % ((i + 1) as u64)) as usize;
            order.swap(i, j);
        }

        let seed_car = |arena: &mut Arena,
                        car_slot_i: usize,
                        car_idx: usize,
                        x: f32,
                        y: f32,
                        yaw: f32,
                        car_actually_jumped: &mut [bool],
                        car_jump_times: &mut [f32],
                        car_flip_times: &mut [f32],
                        car_was_flipping: &mut [bool]| {
            let phys = PhysState {
                pos: Vec3A::new(x, y, consts::car::spawn::REST_Z),
                rot_mat: rotator_to_rotmat(0.0, yaw, 0.0),
                vel: Vec3A::ZERO,
                ang_vel: Vec3A::ZERO,
            };
            let mut cs = CarState::from(CarCore::grounded(phys, consts::car::boost::SPAWN_AMOUNT));
            cs.set_contact_flags(true, [false; 4]);
            arena.reset_car_transient_contacts(car_idx);
            arena.seed_car_state(car_idx, cs);
            arena.set_car_controls(car_idx, CarControls::DEFAULT);

            car_actually_jumped[car_slot_i] = false;
            car_jump_times[car_slot_i] = 0.0;
            car_flip_times[car_slot_i] = 0.0;
            car_was_flipping[car_slot_i] = false;
        };

        for slot in 0..num_blue {
            let sp = locs[order[slot]];
            seed_car(
                arena,
                slot,
                ordered_car_idxs[slot],
                sp.x,
                sp.y,
                sp.yaw_ang,
                car_actually_jumped,
                car_jump_times,
                car_flip_times,
                car_was_flipping,
            );
        }
        for slot in 0..num_orange {
            let sp = locs[order[slot]];
            seed_car(
                arena,
                num_blue + slot,
                ordered_car_idxs[num_blue + slot],
                -sp.x,
                -sp.y,
                sp.yaw_ang + std::f32::consts::PI,
                car_actually_jumped,
                car_jump_times,
                car_flip_times,
                car_was_flipping,
            );
        }

        let mut bs = BallState::DEFAULT;
        bs.wake();
        arena.set_ball_state(bs);
        arena.wake_ball();

        for i in 0..arena.num_boost_pads() {
            arena.set_boost_pad_state(i, BoostPadState::DEFAULT);
        }

        0
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_procedural(
        arena: &mut Arena,
        ordered_car_idxs: &[usize],
        num_blue: usize,
        num_orange: usize,
        car_actually_jumped: &mut [bool],
        car_jump_times: &mut [f32],
        car_flip_times: &mut [f32],
        car_was_flipping: &mut [bool],
        rng: &mut DeterministicRng,
    ) -> u64 {
        arena.clear_persistent_manifolds();

        let mut bs = BallState::DEFAULT;
        bs.phys.pos = Vec3A::new(
            rng.uniform(-3200.0, 3200.0),
            rng.uniform(-4000.0, 4000.0),
            rng.uniform(110.0, 1400.0),
        );
        bs.phys.vel = Vec3A::new(
            rng.uniform(-1500.0, 1500.0),
            rng.uniform(-1500.0, 1500.0),
            rng.uniform(-400.0, 600.0),
        );
        bs.phys.ang_vel = Vec3A::new(
            rng.uniform(-3.0, 3.0),
            rng.uniform(-3.0, 3.0),
            rng.uniform(-3.0, 3.0),
        );
        bs.wake();
        arena.set_ball_state(bs);
        arena.wake_ball();

        let n_players = num_blue + num_orange;
        for (i, &car_idx) in ordered_car_idxs[..n_players].iter().enumerate() {
            let is_blue = i < num_blue;
            let y_lo = if is_blue { -4200.0 } else { -1500.0 };
            let y_hi = if is_blue { 1500.0 } else { 4200.0 };
            let phys = PhysState {
                pos: Vec3A::new(
                    rng.uniform(-3200.0, 3200.0),
                    rng.uniform(y_lo, y_hi),
                    consts::car::spawn::REST_Z,
                ),
                rot_mat: rotator_to_rotmat(
                    0.0,
                    rng.uniform(-std::f32::consts::PI, std::f32::consts::PI),
                    0.0,
                ),
                vel: Vec3A::new(
                    rng.uniform(-1200.0, 1200.0),
                    rng.uniform(-1200.0, 1200.0),
                    0.0,
                ),
                ang_vel: Vec3A::ZERO,
            };
            let mut cs = CarState::from(CarCore::grounded(phys, rng.uniform(0.0, 100.0)));
            cs.set_contact_flags(true, [false; 4]);
            arena.reset_car_transient_contacts(car_idx);
            arena.seed_car_state(car_idx, cs);
            arena.set_car_controls(car_idx, CarControls::DEFAULT);

            car_actually_jumped[i] = false;
            car_jump_times[i] = 0.0;
            car_flip_times[i] = 0.0;
            car_was_flipping[i] = false;
        }

        for i in 0..NUM_BOOST_PADS.min(arena.num_boost_pads()) {
            let is_big = arena.get_boost_pad_config(i).is_big;
            let active = (rng.next_u64() & 1) != 0 || !is_big;
            let cooldown = if active { 0.0 } else { rng.uniform(1.0, 8.0) };
            arena.set_boost_pad_state(
                i,
                BoostPadState {
                    touching_car_idxs: Vec::new(),
                    cooldown,
                },
            );
        }

        0
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reset_arena(
        &self,
        arena: &mut Arena,
        ordered_car_idxs: &[usize],
        num_blue: usize,
        num_orange: usize,
        car_actually_jumped: &mut [bool],
        car_jump_times: &mut [f32],
        car_flip_times: &mut [f32],
        car_was_flipping: &mut [bool],
        pad_sym: &BoostPadSymmetry,
        rng: &mut DeterministicRng,
    ) -> (u64, u8) {
        let (w, snaps) = {
            let guard = self.inner.read().unwrap();
            (guard.weights, Arc::clone(&guard.snapshots))
        };

        let u = rng.uniform_01() as f32;
        let mode = if u < w[SETTER_KICKOFF] {
            SETTER_KICKOFF
        } else if u < w[SETTER_KICKOFF] + w[SETTER_PROCEDURAL] {
            SETTER_PROCEDURAL
        } else {
            SETTER_SNAPSHOT
        };

        if mode == SETTER_SNAPSHOT && !snaps.is_empty() {
            let idx = (rng.next_u64() % (snaps.len() as u64)) as usize;
            let mut snap = snaps[idx];
            if usize::from(snap.num_blue) == num_blue && usize::from(snap.num_orange) == num_orange
            {
                let sym_bits = rng.next_u64();
                if (sym_bits & 1) != 0 {
                    snap = mirror_snapshot_left_right(&snap, pad_sym);
                }
                if num_blue == num_orange && (sym_bits & 2) != 0 {
                    snap = swap_snapshot_teams(&snap, pad_sym);
                }
                apply_snapshot(
                    arena,
                    ordered_car_idxs,
                    car_actually_jumped,
                    car_jump_times,
                    car_flip_times,
                    car_was_flipping,
                    pad_sym,
                    &snap,
                )
                .expect("reset_arena: apply_snapshot lineup mismatch");
                return (snap.tick_count, SETTER_SNAPSHOT as u8);
            }
        }

        if mode == SETTER_PROCEDURAL {
            let tick = Self::apply_procedural(
                arena,
                ordered_car_idxs,
                num_blue,
                num_orange,
                car_actually_jumped,
                car_jump_times,
                car_flip_times,
                car_was_flipping,
                rng,
            );
            (tick, SETTER_PROCEDURAL as u8)
        } else {
            let tick = Self::apply_kickoff(
                arena,
                ordered_car_idxs,
                num_blue,
                num_orange,
                car_actually_jumped,
                car_jump_times,
                car_flip_times,
                car_was_flipping,
                rng,
            );
            (tick, SETTER_KICKOFF as u8)
        }
    }
}
