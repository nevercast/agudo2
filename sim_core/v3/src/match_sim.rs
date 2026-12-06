use rocketsim::{
    Arena, ArenaConfig, ArenaEvent, ArenaMemWeightMode, ArenaStepBuffers, BallState,
    BoostPadState, CarBodyConfig, CarControls, CarCore, CarState, GameMode, PhysState, Team,
    Vec3A, consts,
};

use crate::action_90v2::{Action90V2, NUM_ACTIONS_90V2};
use crate::arena_group::init_rocketsim;
use crate::obs_entity::{ENTITY_COUNT, ENTITY_DIM, PadObsView, build_entity_obs_for_player};
use crate::setters::{DeterministicRng, splitmix64};
use crate::snapshot::{
    ArenaSnapshot, BoostPadSymmetry, MAX_CARS, NUM_BOOST_PADS, capture_snapshot,
    rotator_to_rotmat,
};

/// Single-arena RocketSim v3 match simulator supporting uneven team rosters (up to 3v3).
///
/// Designed for full regulation match playback (e.g. 1v1, 2v2, 3v3, 2v3, 1v3) on CPU without
/// touching the high-SPS training `SimGroup` hot path.
pub struct MatchSim {
    arena: Arena,
    step_buffers: ArenaStepBuffers,
    num_blue: usize,
    num_orange: usize,
    num_players: usize,
    ordered_car_idxs: [usize; MAX_CARS],
    car_teams: [Team; MAX_CARS],
    car_actually_jumped: [bool; MAX_CARS],
    car_jump_times: [f32; MAX_CARS],
    car_flip_times: [f32; MAX_CARS],
    car_was_flipping: [bool; MAX_CARS],
    touched_ball: [bool; MAX_CARS],
    last_touch_player: Option<usize>,
    last_touch_team: Option<u8>,
    rng: DeterministicRng,
    logical_tick_count: u64,
    pad_sym: &'static BoostPadSymmetry,
}

impl MatchSim {
    pub fn new(
        num_blue: usize,
        num_orange: usize,
        seed: u64,
        collision_meshes_dir: &str,
    ) -> Result<Self, String> {
        if num_blue > 3 || num_orange > 3 {
            return Err("MatchSim: num_blue and num_orange must each be in 0..=3".into());
        }
        let num_players = num_blue + num_orange;
        if num_players == 0 {
            return Err("MatchSim: total players (num_blue + num_orange) must be >= 1".into());
        }

        if !collision_meshes_dir.is_empty() {
            init_rocketsim(collision_meshes_dir, true)?;
        } else if !rocketsim::is_initialized() {
            return Err(
                "MatchSim: RocketSim not initialized and collision_meshes_dir is empty".into(),
            );
        }

        let _ = Action90V2::instance();
        let pad_sym = BoostPadSymmetry::default_soccar();

        let arena_seed = splitmix64(seed ^ 0x4D41_5443_4853_494D);
        let mut arena_cfg = ArenaConfig::new(GameMode::Soccar)
            .with_mem_weight_mode(ArenaMemWeightMode::Balanced)
            .with_rng_seed(splitmix64(arena_seed ^ 0x4352_4541_5445));
        arena_cfg.no_ball_rot = false;
        let mut arena = Arena::try_new_with_config(arena_cfg)
            .map_err(|e| format!("MatchSim: Arena::try_new_with_config failed: {e}"))?;

        let mut ordered_car_idxs = [0usize; MAX_CARS];
        let mut car_teams = [Team::Blue; MAX_CARS];
        for i in 0..num_blue {
            ordered_car_idxs[i] = arena.add_car(Team::Blue, CarBodyConfig::OCTANE);
            car_teams[i] = Team::Blue;
        }
        for i in 0..num_orange {
            ordered_car_idxs[num_blue + i] = arena.add_car(Team::Orange, CarBodyConfig::OCTANE);
            car_teams[num_blue + i] = Team::Orange;
        }

        let mut sim = Self {
            arena,
            step_buffers: ArenaStepBuffers::new(),
            num_blue,
            num_orange,
            num_players,
            ordered_car_idxs,
            car_teams,
            car_actually_jumped: [false; MAX_CARS],
            car_jump_times: [0.0; MAX_CARS],
            car_flip_times: [0.0; MAX_CARS],
            car_was_flipping: [false; MAX_CARS],
            touched_ball: [false; MAX_CARS],
            last_touch_player: None,
            last_touch_team: None,
            rng: DeterministicRng::new(arena_seed),
            logical_tick_count: 0,
            pad_sym,
        };
        sim.reset_kickoff(None);
        Ok(sim)
    }

    /// Reset ball, boost pads, and cars into an authentic Rocket League kickoff formation.
    ///
    /// For uneven matchups (e.g. 2v3, 1v3), `max(num_blue, num_orange)` distinct spawn slots are
    /// sampled from the 5 official Soccar kickoff positions and ordered closest-to-ball first so
    /// both teams always mirror the closest kickoff slots fairly, while extra players on the
    /// larger team occupy valid secondary/back kickoff positions.
    pub fn reset_kickoff(&mut self, override_seed: Option<u64>) -> Vec<usize> {
        if let Some(s) = override_seed {
            self.rng = DeterministicRng::new(splitmix64(s));
        }

        self.arena.clear_persistent_manifolds();

        let locs = consts::car::spawn::get_kickoff_spawn_locations(GameMode::Soccar);
        let mut order = [0usize, 1, 2, 3, 4];
        for i in (1..order.len()).rev() {
            let j = (self.rng.next_u64() % ((i + 1) as u64)) as usize;
            order.swap(i, j);
        }

        let max_side = self.num_blue.max(self.num_orange);
        let mut chosen: Vec<usize> = order[..max_side].to_vec();
        // Sort closest-to-center first (preserving shuffled tie-breaking between symmetric diagonals
        // and symmetric off-center back spawns) so both teams always share mirrored front slots.
        chosen.sort_by(|&a, &b| {
            let sa = locs[a];
            let sb = locs[b];
            let da = sa.x * sa.x + sa.y * sa.y;
            let db = sb.x * sb.x + sb.y * sb.y;
            da.total_cmp(&db)
        });

        for slot in 0..self.num_blue {
            let sp = locs[chosen[slot]];
            self.place_kickoff_car(slot, sp.x, sp.y, sp.yaw_ang);
        }
        for slot in 0..self.num_orange {
            let sp = locs[chosen[slot]];
            self.place_kickoff_car(
                self.num_blue + slot,
                -sp.x,
                -sp.y,
                sp.yaw_ang + std::f32::consts::PI,
            );
        }

        let mut bs = BallState::DEFAULT;
        bs.wake();
        self.arena.set_ball_state(bs);
        self.arena.wake_ball();

        for i in 0..self.arena.num_boost_pads() {
            self.arena.set_boost_pad_state(i, BoostPadState::DEFAULT);
        }

        self.touched_ball.fill(false);
        self.last_touch_player = None;
        self.last_touch_team = None;
        chosen
    }

    fn place_kickoff_car(&mut self, slot_i: usize, x: f32, y: f32, yaw: f32) {
        let car_idx = self.ordered_car_idxs[slot_i];
        let phys = PhysState {
            pos: Vec3A::new(x, y, consts::car::spawn::REST_Z),
            rot_mat: rotator_to_rotmat(0.0, yaw, 0.0),
            vel: Vec3A::ZERO,
            ang_vel: Vec3A::ZERO,
        };
        let mut cs = CarState::from(CarCore::grounded(phys, consts::car::boost::SPAWN_AMOUNT));
        cs.set_contact_flags(true, [false; 4]);
        self.arena.reset_car_transient_contacts(car_idx);
        self.arena.seed_car_state(car_idx, cs);
        self.arena.set_car_controls(car_idx, CarControls::DEFAULT);

        self.car_actually_jumped[slot_i] = false;
        self.car_jump_times[slot_i] = 0.0;
        self.car_flip_times[slot_i] = 0.0;
        self.car_was_flipping[slot_i] = false;
    }

    pub fn set_controls(&mut self, controls: &[[f32; 8]]) -> Result<(), String> {
        if controls.len() != self.num_players {
            return Err(format!(
                "MatchSim::set_controls expects {} control vectors, got {}",
                self.num_players,
                controls.len()
            ));
        }
        for (i, c) in controls.iter().enumerate() {
            let ctrl = CarControls {
                throttle: c[0].clamp(-1.0, 1.0),
                steer: c[1].clamp(-1.0, 1.0),
                pitch: c[2].clamp(-1.0, 1.0),
                yaw: c[3].clamp(-1.0, 1.0),
                roll: c[4].clamp(-1.0, 1.0),
                jump: c[5] > 0.5,
                boost: c[6] > 0.5,
                handbrake: c[7] > 0.5,
            };
            self.arena.set_car_controls(self.ordered_car_idxs[i], ctrl);
        }
        Ok(())
    }

    pub fn set_car_controls_single(&mut self, player_idx: usize, c: [f32; 8]) -> Result<(), String> {
        if player_idx >= self.num_players {
            return Err("MatchSim::set_car_controls_single: player_idx out of range".into());
        }
        let ctrl = CarControls {
            throttle: c[0].clamp(-1.0, 1.0),
            steer: c[1].clamp(-1.0, 1.0),
            pitch: c[2].clamp(-1.0, 1.0),
            yaw: c[3].clamp(-1.0, 1.0),
            roll: c[4].clamp(-1.0, 1.0),
            jump: c[5] > 0.5,
            boost: c[6] > 0.5,
            handbrake: c[7] > 0.5,
        };
        self.arena
            .set_car_controls(self.ordered_car_idxs[player_idx], ctrl);
        Ok(())
    }

    pub fn step_ticks(&mut self, n_ticks: usize) {
        self.touched_ball.fill(false);
        for _ in 0..n_ticks {
            let events = self.arena.step_tick_with_buffers(&mut self.step_buffers);
            for ev in events {
                if let ArenaEvent::CarHitBall(hit) = ev {
                    if let Some(slot_i) = self.ordered_car_idxs[..self.num_players]
                        .iter()
                        .position(|&id| id == hit.car_idx)
                    {
                        self.touched_ball[slot_i] = true;
                        self.last_touch_player = Some(slot_i);
                        self.last_touch_team = Some(match self.car_teams[slot_i] {
                            Team::Blue => 0,
                            Team::Orange => 1,
                        });
                    }
                }
            }
            self.logical_tick_count += 1;

            for slot_i in 0..self.num_players {
                let cs = self.arena.get_car_state(self.ordered_car_idxs[slot_i]);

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
    }

    /// Returns 0 if Blue scored (in Orange goal y > 0), 1 if Orange scored (in Blue goal y < 0),
    /// or -1 if no goal has been scored.
    pub fn ball_scored_team(&self) -> i32 {
        if !self.arena.is_ball_scored() {
            return -1;
        }
        if self.arena.get_ball_state().phys.pos.y > 0.0 {
            0
        } else {
            1
        }
    }

    /// Apply a radial Rocket League-style goal explosion impulse to all live cars.
    pub fn apply_goal_explosion(&mut self, gx: f32, gy: f32, gz: f32) {
        let origin = Vec3A::new(gx, gy, gz);
        let radius = 4800.0f32;
        for slot_i in 0..self.num_players {
            let car_idx = self.ordered_car_idxs[slot_i];
            let mut cs = self.arena.get_car_state(car_idx).clone();
            if cs.is_demoed {
                continue;
            }
            let diff = cs.phys.pos - origin;
            let dist = diff.length();
            if dist < radius {
                let falloff = (1.0 - dist / radius).powf(0.85);
                let dir = if dist > 1e-3 {
                    diff / dist
                } else {
                    Vec3A::new(0.0, if gy > 0.0 { -1.0 } else { 1.0 }, 0.4).normalize()
                };
                let speed_boost = 2100.0 * falloff;
                cs.phys.vel += Vec3A::new(
                    dir.x * speed_boost,
                    dir.y * speed_boost,
                    (dir.z * speed_boost + 420.0 * falloff).max(160.0 * falloff),
                );
                cs.phys.ang_vel += Vec3A::new(
                    (slot_i as f32 - 2.0) * 1.4 * falloff,
                    3.2 * falloff,
                    -2.1 * falloff,
                );
                cs.set_contact_flags(false, [false; 4]);
                self.arena.seed_car_state(car_idx, cs);
            }
        }
    }

    /// Fill canonical EntityTx observations `[num_players, 42, 26]` float32,
    /// `[num_players, 42]` uint8 entity_mask, and `[num_players, 90]` uint8 action_mask.
    pub fn fill_all_obs(
        &self,
        out_entities_ptr: usize,
        out_entity_mask_ptr: usize,
        out_action_mask_ptr: usize,
    ) -> Result<(), String> {
        if out_entities_ptr == 0 || out_entity_mask_ptr == 0 || out_action_mask_ptr == 0 {
            return Err("MatchSim::fill_all_obs received null pointer".into());
        }
        let n = self.num_players;
        let car_states: [&CarState; MAX_CARS] = std::array::from_fn(|i| {
            let idx = if i < n { i } else { 0 };
            self.arena.get_car_state(self.ordered_car_idxs[idx])
        });
        let ball_state = self.arena.get_ball_state();
        let pad_views: [PadObsView; NUM_BOOST_PADS] = std::array::from_fn(|k| {
            let ps = self.arena.get_boost_pad_state(self.pad_sym.canon_to_v3[k]);
            PadObsView {
                is_active: ps.is_active(),
                cooldown: ps.cooldown,
            }
        });

        let action_parser = Action90V2::instance();
        let ent_stride = ENTITY_COUNT * ENTITY_DIM;

        for i in 0..n {
            let ent_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    (out_entities_ptr as *mut f32).add(i * ent_stride),
                    ent_stride,
                )
            };
            let mask_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    (out_entity_mask_ptr as *mut u8).add(i * ENTITY_COUNT),
                    ENTITY_COUNT,
                )
            };
            let act_mask_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    (out_action_mask_ptr as *mut u8).add(i * NUM_ACTIONS_90V2),
                    NUM_ACTIONS_90V2,
                )
            };

            build_entity_obs_for_player(
                i,
                n,
                &car_states[..n],
                &self.car_teams[..n],
                &self.car_actually_jumped[..n],
                &self.car_jump_times[..n],
                &self.car_flip_times[..n],
                ball_state,
                &pad_views,
                self.pad_sym,
                ent_slice,
                mask_slice,
            );
            action_parser.write_action_mask(car_states[i], act_mask_slice);
        }
        Ok(())
    }

    pub fn capture_snapshot(&self) -> ArenaSnapshot {
        capture_snapshot(
            &self.arena,
            &self.ordered_car_idxs[..self.num_players],
            self.logical_tick_count,
            &self.car_actually_jumped[..self.num_players],
            &self.car_jump_times[..self.num_players],
            &self.car_flip_times[..self.num_players],
            self.pad_sym,
        )
    }

    pub fn pad_symmetry(&self) -> &'static BoostPadSymmetry {
        self.pad_sym
    }
    pub const fn num_blue(&self) -> usize {
        self.num_blue
    }
    pub const fn num_orange(&self) -> usize {
        self.num_orange
    }
    pub const fn num_players(&self) -> usize {
        self.num_players
    }
    pub const fn tick_count(&self) -> u64 {
        self.logical_tick_count
    }
    pub fn touched_ball(&self) -> &[bool] {
        &self.touched_ball[..self.num_players]
    }
    pub const fn last_touch_player(&self) -> Option<usize> {
        self.last_touch_player
    }
    pub const fn last_touch_team(&self) -> Option<u8> {
        self.last_touch_team
    }
}
