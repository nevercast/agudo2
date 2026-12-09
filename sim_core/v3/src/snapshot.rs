use std::mem::{offset_of, size_of};
use std::sync::OnceLock;

use rocketsim::{
    ActivationState, Arena, BallState, BoostPadState, CarControls, CarCore, CarState, CarTuning,
    GameMode, HeatseekerInfo, Mat3A, PhysState, Team, Vec3A, consts,
};

pub const MAX_CARS: usize = 6;
pub const NUM_BOOST_PADS: usize = 34;
pub const SNAPSHOT_BYTES: usize = 2864;
pub const MAX_BALL_ANG_VEL: f32 = 6.0;
pub const MAX_CAR_ANG_VEL: f32 = 5.5;

#[inline]
pub fn clamp_vec3a_norm(v: Vec3A, max_norm: f32) -> Vec3A {
    if !v.is_finite() {
        return Vec3A::ZERO;
    }
    let len_sq = v.length_squared();
    let max_sq = max_norm * max_norm;
    if len_sq > max_sq {
        v * (max_norm / len_sq.sqrt())
    } else {
        v
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3Pod {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3Pod {
    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub const fn from_vec3a(v: Vec3A) -> Self {
        let [x, y, z] = v.to_array();
        Self { x, y, z }
    }

    #[inline]
    pub const fn to_vec3a(self) -> Vec3A {
        Vec3A::new(self.x, self.y, self.z)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mat3Pod {
    pub forward: Vec3Pod,
    pub right: Vec3Pod,
    pub up: Vec3Pod,
}

impl Mat3Pod {
    #[inline]
    pub const fn identity() -> Self {
        Self {
            forward: Vec3Pod::new(1.0, 0.0, 0.0),
            right: Vec3Pod::new(0.0, 1.0, 0.0),
            up: Vec3Pod::new(0.0, 0.0, 1.0),
        }
    }

    #[inline]
    pub const fn from_mat3a(m: Mat3A) -> Self {
        Self {
            forward: Vec3Pod::from_vec3a(m.x_axis),
            right: Vec3Pod::from_vec3a(m.y_axis),
            up: Vec3Pod::from_vec3a(m.z_axis),
        }
    }

    #[inline]
    pub const fn to_mat3a(self) -> Mat3A {
        Mat3A::from_cols(
            self.forward.to_vec3a(),
            self.right.to_vec3a(),
            self.up.to_vec3a(),
        )
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ControlsPod {
    pub throttle: f32,
    pub steer: f32,
    pub pitch: f32,
    pub yaw: f32,
    pub roll: f32,
    pub jump: u8,
    pub boost: u8,
    pub handbrake: u8,
}

impl ControlsPod {
    #[inline]
    pub const fn from_car_controls(c: &CarControls) -> Self {
        Self {
            throttle: c.throttle,
            steer: c.steer,
            pitch: c.pitch,
            yaw: c.yaw,
            roll: c.roll,
            jump: if c.jump { 1 } else { 0 },
            boost: if c.boost { 1 } else { 0 },
            handbrake: if c.handbrake { 1 } else { 0 },
        }
    }

    #[inline]
    pub const fn to_car_controls(self) -> CarControls {
        CarControls {
            throttle: self.throttle,
            steer: self.steer,
            pitch: self.pitch,
            yaw: self.yaw,
            roll: self.roll,
            jump: self.jump != 0,
            boost: self.boost != 0,
            handbrake: self.handbrake != 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WheelSnapshot {
    pub steer_angle: f32,
    pub steering: f32,
    pub engine_force: f32,
    pub brake: f32,
    pub lat_friction: f32,
    pub long_friction: f32,
    pub suspension_length: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CarSnapshot {
    pub team: u8,
    pub active: u8,
    pub is_on_ground: u8,
    pub has_jumped: u8,
    pub has_double_jumped: u8,
    pub has_flipped: u8,
    pub is_flipping: u8,
    pub is_jumping: u8,
    pub is_supersonic: u8,
    pub is_auto_flipping: u8,
    pub is_demoed: u8,
    pub world_has_contact: u8,
    pub wheels_with_contact: [u8; 4],

    pub pos: Vec3Pod,
    pub vel: Vec3Pod,
    pub ang_vel: Vec3Pod,
    pub rot_mat: Mat3Pod,

    pub flip_rel_torque: Vec3Pod,
    pub world_contact_normal: Vec3Pod,

    pub jump_time: f32,
    pub flip_time: f32,
    pub air_time: f32,
    pub air_time_since_jump: f32,
    pub boost: f32,
    pub time_spent_boosting: f32,
    pub supersonic_time: f32,
    pub handbrake_val: f32,
    pub auto_flip_timer: f32,
    pub auto_flip_torque_scale: f32,
    pub demo_respawn_timer: f32,

    pub car_contact_other_id: u32,
    pub car_contact_cooldown_timer: f32,

    pub last_controls: ControlsPod,
    pub controls: ControlsPod,
    pub wheels: [WheelSnapshot; 4],
    pub vel_impulse_cache: Vec3Pod,

    pub ball_hit_valid: u8,
    pub ball_hit_rel_pos: Vec3Pod,
    pub ball_hit_ball_pos: Vec3Pod,
    pub ball_hit_extra_vel: Vec3Pod,
    pub ball_hit_tick: u64,
    pub ball_hit_extra_impulse_tick: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BallSnapshot {
    pub pos: Vec3Pod,
    pub vel: Vec3Pod,
    pub ang_vel: Vec3Pod,
    pub rot_mat: Mat3Pod,
    pub hs_y_target_dir: f32,
    pub hs_cur_target_speed: f32,
    pub hs_time_since_hit: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoostPadSnapshot {
    pub is_active: u8,
    pub cooldown: f32,
    pub prev_locked_car_id: u32,
}

impl Default for BoostPadSnapshot {
    fn default() -> Self {
        Self {
            is_active: 1,
            cooldown: 0.0,
            prev_locked_car_id: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArenaSnapshot {
    pub version: u32,
    pub num_blue: u8,
    pub num_orange: u8,
    pub tick_count: u64,
    pub ball: BallSnapshot,
    pub cars: [CarSnapshot; MAX_CARS],
    pub boost_pads: [BoostPadSnapshot; NUM_BOOST_PADS],
}

// Compile-time layout assertions guaranteeing binary compatibility with C++ snapshot.hpp.
const _: () = {
    assert!(size_of::<Vec3Pod>() == 12);
    assert!(size_of::<Mat3Pod>() == 36);
    assert!(size_of::<ControlsPod>() == 24);
    assert!(size_of::<WheelSnapshot>() == 28);
    assert!(size_of::<CarSnapshot>() == 392);
    assert!(size_of::<BallSnapshot>() == 84);
    assert!(size_of::<BoostPadSnapshot>() == 12);
    assert!(size_of::<ArenaSnapshot>() == SNAPSHOT_BYTES);

    assert!(offset_of!(ArenaSnapshot, version) == 0);
    assert!(offset_of!(ArenaSnapshot, num_blue) == 4);
    assert!(offset_of!(ArenaSnapshot, num_orange) == 5);
    assert!(offset_of!(ArenaSnapshot, tick_count) == 8);
    assert!(offset_of!(ArenaSnapshot, ball) == 16);
    assert!(offset_of!(ArenaSnapshot, cars) == 104);
    assert!(offset_of!(ArenaSnapshot, boost_pads) == 2456);
};

impl Default for ArenaSnapshot {
    fn default() -> Self {
        // SAFETY: All fields are primitives / arrays of primitives and zero bitpattern is valid,
        // then we populate non-zero default headers/pads so padding bytes are deterministically 0.
        let mut s: Self = unsafe { std::mem::zeroed() };
        s.version = 1;
        s.ball.rot_mat = Mat3Pod::identity();
        for pad in &mut s.boost_pads {
            pad.is_active = 1;
        }
        s
    }
}

impl ArenaSnapshot {
    /// Serialize into exact 2864-byte C-ABI representation (respecting explicit header padding).
    pub fn to_bytes(&self) -> [u8; SNAPSHOT_BYTES] {
        let mut out = [0u8; SNAPSHOT_BYTES];
        unsafe {
            std::ptr::copy_nonoverlapping(
                (self as *const Self).cast::<u8>(),
                out.as_mut_ptr(),
                SNAPSHOT_BYTES,
            );
        }
        // Zero known C++ struct padding regions deterministically:
        // 1. ArenaSnapshot: [6..8), [100..104)
        out[6..8].fill(0);
        out[100..104].fill(0);
        // 2. Each BoostPadSnapshot: +[1..4)
        for k in 0..NUM_BOOST_PADS {
            let base = 2456 + k * 12;
            out[base + 1..base + 4].fill(0);
        }
        // 3. Each CarSnapshot: last_controls+[23..24), controls+[23..24), ball_hit_valid+[337..340)
        for i in 0..MAX_CARS {
            let cbase = 104 + i * 392;
            out[cbase + offset_of!(CarSnapshot, last_controls) + 23
                ..cbase + offset_of!(CarSnapshot, last_controls) + 24]
                .fill(0);
            out[cbase + offset_of!(CarSnapshot, controls) + 23
                ..cbase + offset_of!(CarSnapshot, controls) + 24]
                .fill(0);
            let bhv = offset_of!(CarSnapshot, ball_hit_valid);
            out[cbase + bhv + 1..cbase + bhv + 4].fill(0);
        }
        out
    }

    /// Deserialize from exact 2864-byte C-ABI byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() != SNAPSHOT_BYTES {
            return Err("ArenaSnapshot byte size mismatch");
        }
        let mut snap: Self = unsafe { std::mem::zeroed() };
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                (&mut snap as *mut Self).cast::<u8>(),
                SNAPSHOT_BYTES,
            );
        }
        Ok(snap)
    }
}

/// Convert UE3 / RocketSim (pitch, yaw, roll) in radians to `(forward, right, up)` `Mat3A`.
/// Matches `RocketSim::Angle(yaw, pitch, roll).ToRotMat()` and `actor_state.py::rotator_to_rotmat`.
#[inline]
pub fn rotator_to_rotmat(pitch: f32, yaw: f32, roll: f32) -> Mat3A {
    let (sp, cp) = pitch.sin_cos();
    let (sy, cy) = yaw.sin_cos();
    let (sr, cr) = roll.sin_cos();

    let forward = Vec3A::new(cp * cy, cp * sy, sp);
    let right = Vec3A::new(sp * sr * cy - cr * sy, sp * sr * sy + cr * cy, -cp * sr);
    let up = Vec3A::new(-sp * cr * cy - sr * sy, -sp * cr * sy + sr * cy, cp * cr);
    Mat3A::from_cols(forward, right, up)
}

/// Convert RocketSim `Mat3A` (`x_axis=forward`, `y_axis=right`, `z_axis=up`) to `(pitch, yaw, roll)`.
/// Matches `RocketSim::Angle::FromRotMat` and `actor_state.py::rotmat_to_euler`.
#[inline]
pub fn rotmat_to_euler(rot_mat: Mat3A) -> (f32, f32, f32) {
    let fwd = rot_mat.x_axis;
    let right = rot_mat.y_axis;
    let up = rot_mat.z_axis;
    let fz = fwd.z.clamp(-1.0, 1.0);
    let pitch = fz.asin();
    let horiz = fwd.x.hypot(fwd.y);
    let (yaw, roll) = if horiz < 1e-7 {
        if fz > 0.0 {
            (0.0, right.x.atan2(right.y))
        } else {
            (0.0, (-right.x).atan2(right.y))
        }
    } else {
        (fwd.y.atan2(fwd.x), (-right.z).atan2(up.z))
    };
    (pitch, yaw, roll)
}

#[inline]
fn mirror_x_vec(v: Vec3Pod) -> Vec3Pod {
    Vec3Pod::new(-v.x, v.y, v.z)
}

#[inline]
fn mirror_x_angvel(w: Vec3Pod) -> Vec3Pod {
    Vec3Pod::new(w.x, -w.y, -w.z)
}

#[inline]
fn mirror_x_mat(m: Mat3Pod) -> Mat3Pod {
    // Reflection S = diag(-1, 1, 1) with right-handedness preserved:
    // forward' = (-fx, fy, fz), right' = (rx, -ry, -rz), up' = (-ux, uy, uz)
    Mat3Pod {
        forward: Vec3Pod::new(-m.forward.x, m.forward.y, m.forward.z),
        right: Vec3Pod::new(m.right.x, -m.right.y, -m.right.z),
        up: Vec3Pod::new(-m.up.x, m.up.y, m.up.z),
    }
}

#[inline]
fn rot180_vec(v: Vec3Pod) -> Vec3Pod {
    Vec3Pod::new(-v.x, -v.y, v.z)
}

#[inline]
fn rot180_mat(m: Mat3Pod) -> Mat3Pod {
    Mat3Pod {
        forward: rot180_vec(m.forward),
        right: rot180_vec(m.right),
        up: rot180_vec(m.up),
    }
}

#[inline]
fn mirror_x_controls(c: ControlsPod) -> ControlsPod {
    ControlsPod {
        steer: -c.steer,
        yaw: -c.yaw,
        roll: -c.roll,
        ..c
    }
}

fn find_nearest_pad(
    positions: &[Vec3Pod; NUM_BOOST_PADS],
    is_big: &[u8; NUM_BOOST_PADS],
    tx: f32,
    ty: f32,
    target_big: u8,
) -> usize {
    let mut best: Option<usize> = None;
    let mut best_d2 = f32::INFINITY;
    for j in 0..NUM_BOOST_PADS {
        if is_big[j] != target_big {
            continue;
        }
        let dx = positions[j].x - tx;
        let dy = positions[j].y - ty;
        let d2 = dx * dx + dy * dy;
        if d2 < best_d2 {
            best_d2 = d2;
            best = Some(j);
        }
    }
    match best {
        Some(idx) if best_d2 <= 25.0 => idx,
        _ => panic!("BoostPadSymmetry: failed to match symmetric boost pad at ({tx}, {ty})"),
    }
}

#[derive(Clone, Debug)]
pub struct BoostPadSymmetry {
    pub positions: [Vec3Pod; NUM_BOOST_PADS],
    pub is_big: [u8; NUM_BOOST_PADS],
    pub mirror_x: [usize; NUM_BOOST_PADS],
    pub swap_teams: [usize; NUM_BOOST_PADS],
    pub canon_to_v3: [usize; NUM_BOOST_PADS],
    pub v3_to_canon: [usize; NUM_BOOST_PADS],
}

impl BoostPadSymmetry {
    fn from_canonical_and_v3(v3_positions: &[(Vec3A, bool); NUM_BOOST_PADS]) -> Self {
        let big_locs = consts::boost_pads::get_locations(GameMode::Soccar, true);
        let small_locs = consts::boost_pads::get_locations(GameMode::Soccar, false);
        assert_eq!(big_locs.len(), 6);
        assert_eq!(small_locs.len(), 28);

        let mut positions = [Vec3Pod::default(); NUM_BOOST_PADS];
        let mut is_big = [0u8; NUM_BOOST_PADS];
        for i in 0..6 {
            positions[i] = Vec3Pod::from_vec3a(big_locs[i]);
            is_big[i] = 1;
        }
        for i in 0..28 {
            positions[6 + i] = Vec3Pod::from_vec3a(small_locs[i]);
            is_big[6 + i] = 0;
        }

        let mut mirror_x = [0usize; NUM_BOOST_PADS];
        let mut swap_teams = [0usize; NUM_BOOST_PADS];
        for i in 0..NUM_BOOST_PADS {
            let p = positions[i];
            mirror_x[i] = find_nearest_pad(&positions, &is_big, -p.x, p.y, is_big[i]);
            swap_teams[i] = find_nearest_pad(&positions, &is_big, -p.x, -p.y, is_big[i]);
        }

        let mut canon_to_v3 = [usize::MAX; NUM_BOOST_PADS];
        let mut v3_to_canon = [usize::MAX; NUM_BOOST_PADS];
        for (v3_idx, &(pos, big)) in v3_positions.iter().enumerate() {
            let canon_idx = find_nearest_pad(
                &positions,
                &is_big,
                pos.x,
                pos.y,
                if big { 1 } else { 0 },
            );
            assert_eq!(
                canon_to_v3[canon_idx], usize::MAX,
                "Duplicate v3 pad match for canonical index {canon_idx}"
            );
            canon_to_v3[canon_idx] = v3_idx;
            v3_to_canon[v3_idx] = canon_idx;
        }
        assert!(canon_to_v3.iter().all(|&x| x < NUM_BOOST_PADS));

        Self {
            positions,
            is_big,
            mirror_x,
            swap_teams,
            canon_to_v3,
            v3_to_canon,
        }
    }

    /// Build canonical<->v3 boost pad lookup directly from a live RocketSim Soccar `Arena`.
    pub fn from_arena(arena: &Arena) -> Self {
        assert_eq!(
            arena.num_boost_pads(),
            NUM_BOOST_PADS,
            "Expected 34 Soccar boost pads"
        );
        let mut v3_pads = [(Vec3A::ZERO, false); NUM_BOOST_PADS];
        for (i, slot) in v3_pads.iter_mut().enumerate() {
            let cfg = arena.get_boost_pad_config(i);
            *slot = (cfg.pos, cfg.is_big);
        }
        Self::from_canonical_and_v3(&v3_pads)
    }

    /// Build default canonical<->v3 Soccar symmetry table (v3 sorts pads by `(y, x)`).
    pub fn default_soccar() -> &'static Self {
        static DEFAULT: OnceLock<BoostPadSymmetry> = OnceLock::new();
        DEFAULT.get_or_init(|| {
            let big_locs = consts::boost_pads::get_locations(GameMode::Soccar, true);
            let small_locs = consts::boost_pads::get_locations(GameMode::Soccar, false);
            let mut sorted: Vec<(Vec3A, bool)> = Vec::with_capacity(NUM_BOOST_PADS);
            for &p in big_locs {
                sorted.push((p, true));
            }
            for &p in small_locs {
                sorted.push((p, false));
            }
            sorted.sort_by(|a, b| a.0.y.total_cmp(&b.0.y).then_with(|| a.0.x.total_cmp(&b.0.x)));
            let arr: [(Vec3A, bool); NUM_BOOST_PADS] = sorted.try_into().unwrap();
            Self::from_canonical_and_v3(&arr)
        })
    }
}

/// Capture lossless 2864-byte POD snapshot from a v3 `Arena` (cars ordered Blue[0..nb], Orange[0..no]).
#[allow(clippy::too_many_arguments)]
pub fn capture_snapshot(
    arena: &Arena,
    ordered_car_idxs: &[usize],
    logical_tick_count: u64,
    car_actually_jumped: &[bool],
    car_jump_times: &[f32],
    car_flip_times: &[f32],
    pad_sym: &BoostPadSymmetry,
) -> ArenaSnapshot {
    assert!(
        ordered_car_idxs.len() <= MAX_CARS,
        "capture_snapshot: too many cars"
    );
    let mut snap = ArenaSnapshot::default();
    snap.version = 1;
    snap.tick_count = logical_tick_count;

    let bs = arena.get_ball_state();
    snap.ball.pos = Vec3Pod::from_vec3a(bs.phys.pos);
    snap.ball.vel = Vec3Pod::from_vec3a(bs.phys.vel);
    snap.ball.ang_vel = Vec3Pod::from_vec3a(bs.phys.ang_vel);
    snap.ball.rot_mat = Mat3Pod::from_mat3a(bs.phys.rot_mat);
    snap.ball.hs_y_target_dir = f32::from(bs.hs_info.y_target_dir);
    snap.ball.hs_cur_target_speed = bs.hs_info.cur_target_speed;
    snap.ball.hs_time_since_hit = bs.hs_info.time_since_hit;

    let mut nb: u8 = 0;
    let mut no: u8 = 0;
    for (slot_i, &car_idx) in ordered_car_idxs.iter().enumerate() {
        let (info, cs) = arena.get_car_info_and_state(car_idx);
        let controls = arena.get_car_controls(car_idx);
        let dst = &mut snap.cars[slot_i];
        let team_u8 = if info.team == Team::Blue { 0 } else { 1 };
        dst.team = team_u8;
        if team_u8 == 0 {
            nb += 1;
        } else {
            no += 1;
        }
        let on_ground = cs.is_on_ground();
        let actually_jumped = car_actually_jumped[slot_i];
        dst.active = 1;
        dst.is_on_ground = if on_ground { 1 } else { 0 };
        dst.has_jumped = if actually_jumped { 1 } else { 0 };
        dst.has_double_jumped = if !on_ground && cs.has_double_jumped { 1 } else { 0 };
        dst.has_flipped = if !on_ground && cs.has_flipped { 1 } else { 0 };
        dst.is_flipping = if !on_ground && cs.is_flipping { 1 } else { 0 };
        dst.is_jumping = if cs.is_jumping { 1 } else { 0 };
        dst.is_supersonic = if cs.is_supersonic { 1 } else { 0 };
        dst.is_auto_flipping = if cs.is_auto_flipping { 1 } else { 0 };
        dst.is_demoed = if cs.is_demoed { 1 } else { 0 };

        if let Some(wn) = cs.world_contact_normal() {
            dst.world_has_contact = 1;
            dst.world_contact_normal = Vec3Pod::from_vec3a(wn);
        } else {
            dst.world_has_contact = 0;
            dst.world_contact_normal = Vec3Pod::default();
        }
        let wc = cs.wheels_with_contact();
        for w in 0..4 {
            dst.wheels_with_contact[w] = if wc[w].is_some() { 1 } else { 0 };
        }

        dst.pos = Vec3Pod::from_vec3a(cs.phys.pos);
        dst.vel = Vec3Pod::from_vec3a(cs.phys.vel);
        dst.ang_vel = Vec3Pod::from_vec3a(cs.phys.ang_vel);
        dst.rot_mat = Mat3Pod::from_mat3a(cs.phys.rot_mat);
        dst.flip_rel_torque = Vec3Pod::from_vec3a(cs.flip_rel_torque);

        dst.jump_time = car_jump_times[slot_i];
        dst.flip_time = car_flip_times[slot_i];
        dst.air_time = if on_ground { 0.0 } else { cs.air_time };
        dst.air_time_since_jump = if on_ground || !actually_jumped {
            0.0
        } else {
            cs.air_time_since_jump
        };
        dst.boost = cs.boost;
        dst.time_spent_boosting = cs.boosting_time;
        dst.supersonic_time = cs.supersonic_grace_timer;
        dst.handbrake_val = cs.handbrake_val;
        dst.auto_flip_timer = cs.auto_flip_timer;
        dst.auto_flip_torque_scale = cs.auto_flip_torque_scale;
        dst.demo_respawn_timer = cs.demo_respawn_timer;

        dst.car_contact_other_id = cs.bump_cooldown_victim.map_or(0, |v| (v + 1) as u32);
        dst.car_contact_cooldown_timer = cs.bump_cooldown_timer;

        dst.last_controls = ControlsPod::from_car_controls(cs.prev_controls());
        dst.controls = ControlsPod::from_car_controls(controls);

        if let Some(t) = cs.last_extra_hit_tick {
            dst.ball_hit_valid = 1;
            dst.ball_hit_tick = t;
            dst.ball_hit_extra_impulse_tick = t;
        }
    }
    snap.num_blue = nb;
    snap.num_orange = no;

    for canon_k in 0..NUM_BOOST_PADS {
        let v3_idx = pad_sym.canon_to_v3[canon_k];
        let ps = arena.get_boost_pad_state(v3_idx);
        snap.boost_pads[canon_k] = BoostPadSnapshot {
            is_active: if ps.is_active() { 1 } else { 0 },
            cooldown: ps.cooldown,
            prev_locked_car_id: ps
                .touching_car_idxs
                .first()
                .map_or(0, |&idx| (idx + 1) as u32),
        };
    }

    snap
}

/// Apply an `ArenaSnapshot` into a v3 `Arena` with matching lineup size.
#[allow(clippy::too_many_arguments)]
pub fn apply_snapshot(
    arena: &mut Arena,
    ordered_car_idxs: &[usize],
    car_actually_jumped: &mut [bool],
    car_jump_times: &mut [f32],
    car_flip_times: &mut [f32],
    car_was_flipping: &mut [bool],
    pad_sym: &BoostPadSymmetry,
    snap: &ArenaSnapshot,
) -> Result<(), &'static str> {
    let expected = usize::from(snap.num_blue) + usize::from(snap.num_orange);
    if ordered_car_idxs.len() != expected {
        return Err("apply_snapshot: car count mismatch");
    }

    arena.clear_persistent_manifolds();

    let mut bs = BallState::DEFAULT;
    bs.phys = PhysState {
        pos: snap.ball.pos.to_vec3a(),
        rot_mat: snap.ball.rot_mat.to_mat3a(),
        vel: snap.ball.vel.to_vec3a(),
        ang_vel: clamp_vec3a_norm(snap.ball.ang_vel.to_vec3a(), MAX_BALL_ANG_VEL),
    };
    bs.hs_info = HeatseekerInfo {
        y_target_dir: snap.ball.hs_y_target_dir.round().clamp(-1.0, 1.0) as i8,
        cur_target_speed: if snap.ball.hs_cur_target_speed > 0.0 {
            snap.ball.hs_cur_target_speed
        } else {
            consts::heatseeker::INITIAL_TARGET_SPEED
        },
        time_since_hit: snap.ball.hs_time_since_hit,
    };
    bs.activation_state = ActivationState::Active;
    bs.deactivation_time = 0.0;
    arena.set_ball_state(bs);
    arena.wake_ball();

    for (slot_i, &car_idx) in ordered_car_idxs.iter().enumerate() {
        let src = &snap.cars[slot_i];
        let phys = PhysState {
            pos: src.pos.to_vec3a(),
            rot_mat: src.rot_mat.to_mat3a(),
            vel: src.vel.to_vec3a(),
            ang_vel: clamp_vec3a_norm(src.ang_vel.to_vec3a(), MAX_CAR_ANG_VEL),
        };
        let controls = src.controls.to_car_controls();
        let jump_ticks = (src.jump_time * consts::TICK_RATE).round().max(0.0) as u32;
        let victim = if src.car_contact_other_id > 0
            && ((src.car_contact_other_id - 1) as usize) < expected
        {
            Some((src.car_contact_other_id - 1) as usize)
        } else {
            None
        };
        let last_extra_hit_tick = if src.ball_hit_valid != 0 {
            Some(src.ball_hit_extra_impulse_tick)
        } else {
            None
        };

        let mut core = CarCore {
            phys,
            controls,
            has_jumped: src.has_jumped != 0 || src.is_jumping != 0,
            has_double_jumped: src.has_double_jumped != 0,
            has_flipped: src.has_flipped != 0 || src.is_flipping != 0,
            flip_rel_torque: src.flip_rel_torque.to_vec3a(),
            jump_ticks,
            flip_time: src.flip_time,
            is_flipping: src.is_flipping != 0,
            is_jumping: src.is_jumping != 0,
            jump_hold_broken: (src.has_jumped != 0)
                && (src.is_jumping == 0)
                && (src.jump_time < (consts::car::jump::MAX_TICKS as f32 * consts::TICK_TIME)),
            air_time_since_jump: src.air_time_since_jump,
            boost: src.boost.clamp(0.0, consts::car::boost::MAX),
            is_auto_flipping: src.is_auto_flipping != 0,
            auto_flip_timer: src.auto_flip_timer,
            auto_flip_torque_scale: src.auto_flip_torque_scale,
            bump_cooldown_timer: src.car_contact_cooldown_timer,
            bump_cooldown_victim: victim,
            last_extra_hit_tick,
            is_demoed: src.is_demoed != 0,
            demo_respawn_timer: src.demo_respawn_timer,
        };
        if core.is_demoed && core.demo_respawn_timer <= 0.0 {
            core.demo_respawn_timer = consts::car::spawn::RESPAWN_TIME;
        }

        let tuning = CarTuning {
            handbrake_val: src.handbrake_val,
            is_supersonic: src.is_supersonic != 0,
            supersonic_grace_timer: src.supersonic_time,
            time_since_boosted: 0.0,
            boosting_time: src.time_spent_boosting,
            is_boosting: controls.boost,
            air_time: src.air_time,
        };

        let mut cs = CarState::from(core).with_tuning(tuning);
        cs.set_contact_flags(
            src.is_on_ground != 0,
            [
                src.wheels_with_contact[0] != 0,
                src.wheels_with_contact[1] != 0,
                src.wheels_with_contact[2] != 0,
                src.wheels_with_contact[3] != 0,
            ],
        );
        cs.set_world_contact_normal(if src.world_has_contact != 0 {
            Some(src.world_contact_normal.to_vec3a())
        } else {
            None
        });
        cs.set_prev_controls(src.last_controls.to_car_controls());

        arena.seed_car_state(car_idx, cs);
        arena.set_car_controls(car_idx, controls);

        car_actually_jumped[slot_i] = src.has_jumped != 0 || src.is_jumping != 0;
        car_jump_times[slot_i] = src.jump_time;
        car_flip_times[slot_i] = src.flip_time;
        car_was_flipping[slot_i] = src.is_flipping != 0;
    }

    let mut seen_car = [false; MAX_CARS];
    for canon_k in 0..NUM_BOOST_PADS {
        let src_pad = &snap.boost_pads[canon_k];
        let v3_idx = pad_sym.canon_to_v3[canon_k];
        let cooldown = if src_pad.is_active != 0 {
            0.0
        } else if src_pad.cooldown > 0.0 {
            src_pad.cooldown
        } else {
            1e-4
        };
        let mut touching = Vec::new();
        if src_pad.prev_locked_car_id > 0 {
            let cid = (src_pad.prev_locked_car_id - 1) as usize;
            if cid < expected && !seen_car[cid] {
                seen_car[cid] = true;
                touching.push(ordered_car_idxs[cid]);
            }
        }
        arena.set_boost_pad_state(
            v3_idx,
            BoostPadState {
                touching_car_idxs: touching,
                cooldown,
            },
        );
    }

    Ok(())
}

/// Exact left-right reflection across X = 0 (preserves right-handedness and pad correspondence).
pub fn mirror_snapshot_left_right(
    snap: &ArenaSnapshot,
    pad_sym: &BoostPadSymmetry,
) -> ArenaSnapshot {
    let mut out = *snap;

    out.ball.pos = mirror_x_vec(snap.ball.pos);
    out.ball.vel = mirror_x_vec(snap.ball.vel);
    out.ball.ang_vel = mirror_x_angvel(snap.ball.ang_vel);
    out.ball.rot_mat = mirror_x_mat(snap.ball.rot_mat);

    let n_cars = (usize::from(snap.num_blue) + usize::from(snap.num_orange)).min(MAX_CARS);
    for c in &mut out.cars[..n_cars] {
        c.pos = mirror_x_vec(c.pos);
        c.vel = mirror_x_vec(c.vel);
        c.ang_vel = mirror_x_angvel(c.ang_vel);
        c.rot_mat = mirror_x_mat(c.rot_mat);
        c.flip_rel_torque.x = -c.flip_rel_torque.x;
        c.auto_flip_torque_scale = -c.auto_flip_torque_scale;
        c.world_contact_normal = mirror_x_vec(c.world_contact_normal);
        c.last_controls = mirror_x_controls(c.last_controls);
        c.controls = mirror_x_controls(c.controls);
        c.ball_hit_rel_pos = mirror_x_vec(c.ball_hit_rel_pos);
        c.ball_hit_ball_pos = mirror_x_vec(c.ball_hit_ball_pos);
        c.ball_hit_extra_vel = mirror_x_vec(c.ball_hit_extra_vel);

        c.wheels_with_contact.swap(0, 1);
        c.wheels_with_contact.swap(2, 3);
        c.wheels.swap(0, 1);
        c.wheels.swap(2, 3);
        for w in &mut c.wheels {
            w.steer_angle = -w.steer_angle;
            w.steering = -w.steering;
        }
        c.vel_impulse_cache = mirror_x_vec(c.vel_impulse_cache);
    }

    for i in 0..NUM_BOOST_PADS {
        out.boost_pads[pad_sym.mirror_x[i]] = snap.boost_pads[i];
    }

    out
}

/// Exact 180-degree Z-rotation + Blue<->Orange team swap.
pub fn swap_snapshot_teams(snap: &ArenaSnapshot, pad_sym: &BoostPadSymmetry) -> ArenaSnapshot {
    let mut out = *snap;
    out.num_blue = snap.num_orange;
    out.num_orange = snap.num_blue;

    out.ball.pos = rot180_vec(snap.ball.pos);
    out.ball.vel = rot180_vec(snap.ball.vel);
    out.ball.ang_vel = rot180_vec(snap.ball.ang_vel);
    out.ball.rot_mat = rot180_mat(snap.ball.rot_mat);
    out.ball.hs_y_target_dir = -snap.ball.hs_y_target_dir;

    let transform_car = |src: CarSnapshot| -> CarSnapshot {
        let mut c = src;
        c.team = if src.team == 0 { 1 } else { 0 };
        c.pos = rot180_vec(src.pos);
        c.vel = rot180_vec(src.vel);
        c.ang_vel = rot180_vec(src.ang_vel);
        c.rot_mat = rot180_mat(src.rot_mat);
        c.world_contact_normal = rot180_vec(src.world_contact_normal);
        c.ball_hit_rel_pos = rot180_vec(src.ball_hit_rel_pos);
        c.ball_hit_ball_pos = rot180_vec(src.ball_hit_ball_pos);
        c.ball_hit_extra_vel = rot180_vec(src.ball_hit_extra_vel);
        c.vel_impulse_cache = rot180_vec(src.vel_impulse_cache);
        c
    };

    let nb = usize::from(snap.num_blue).min(MAX_CARS);
    let no = usize::from(snap.num_orange).min(MAX_CARS.saturating_sub(nb));
    for i in 0..no {
        out.cars[i] = transform_car(snap.cars[nb + i]);
    }
    for i in 0..nb {
        out.cars[no + i] = transform_car(snap.cars[i]);
    }

    for i in 0..NUM_BOOST_PADS {
        out.boost_pads[pad_sym.swap_teams[i]] = snap.boost_pads[i];
    }

    out
}
