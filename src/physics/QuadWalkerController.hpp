#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>

namespace offroad::physics {

enum class QuadWalkerLeg : std::size_t {
    FL = 0,
    FR = 1,
    RL = 2,
    RR = 3
};

struct QuadWalkerGeometry {
    float chassis_center_y = 1.7000f;
    float belly_clearance_m = 1.2000f;
    float abduct_len_m = 0.2000f;
    float upper_len_m = 0.9500f;
    float lower_len_m = 1.0500f;
    float ankle_to_sole_m = 0.1400f;

    // Exact glTF Y-up (-Z forward, +X right) rest offsets in parent space.
    std::array<std::array<float, 3>, 4> hip_local_offsets{{
        {-0.8500f, -0.2200f, -1.3500f}, // fl
        {+0.8500f, -0.2200f, -1.3500f}, // fr
        {-0.8500f, -0.2200f, +1.3500f}, // rl
        {+0.8500f, -0.2200f, +1.3500f}  // rr
    }};
    std::array<std::array<float, 3>, 4> upper_local_offsets{{
        {-0.2000f, 0.0f, 0.0f}, // fl
        {+0.2000f, 0.0f, 0.0f}, // fr
        {-0.2000f, 0.0f, 0.0f}, // rl
        {+0.2000f, 0.0f, 0.0f}  // rr
    }};
    std::array<std::array<float, 3>, 4> lower_local_offsets{{
        {0.0f, -0.360728f, -0.878849f}, // fl
        {0.0f, -0.360728f, -0.878849f}, // fr
        {0.0f, -0.360728f, +0.878849f}, // rl
        {0.0f, -0.360728f, +0.878849f}  // rr
    }};
    std::array<std::array<float, 3>, 4> foot_local_offsets{{
        {0.0f, -0.979272f, +0.378849f}, // fl
        {0.0f, -0.979272f, +0.378849f}, // fr
        {0.0f, -0.979272f, -0.378849f}, // rl
        {0.0f, -0.979272f, -0.378849f}  // rr
    }};
    // Side sign: -1 left, +1 right.
    std::array<float, 4> side_sign{-1.0f, +1.0f, -1.0f, +1.0f};
    // Front legs bend knee forward (-Z, +1); rear legs bend knee backward (+Z, -1).
    std::array<float, 4> knee_bend_sign{+1.0f, +1.0f, -1.0f, -1.0f};
    // Footprint tuning constants (meters).
    float footprint_width_m = 0.35f;
    float footprint_length_m = 0.45f;
    float slip_smear_threshold_m = 0.06f;
};

struct QuadWalkerLegIkAngles {
    float hip_abduction_rad = 0.0f;    // rotation around local Z
    float upper_pitch_rad = 0.0f;      // target angle from -Y about +X
    float lower_pitch_world_rad = 0.0f;// target lower angle from -Y about +X (in hip frame)
    float upper_delta_rad = 0.0f;      // delta from GLB rest pose
    float lower_delta_rad = 0.0f;      // delta from GLB rest pose (relative to upper)
    float target_distance_m = 0.0f;
    bool clamped = false;
};

struct QuadWalkerLegDiagnostics {
    bool swinging = false;
    bool grounded = true;
    float phase = 0.0f;              // [0, 1)
    float anchor_drift_m = 0.0f;     // XZ drift during stance
    float ik_reach_pct = 0.0f;       // dist / (upper_len + lower_len) * 100
    float last_compaction = 0.0f;    // last stamped footprint compaction [0, 1]
    float water_submersion_m = 0.0f; // meters below water_level_y (0 if dry)
    float dirt_amount = 0.0f;        // combined foot dirt+sand [0, 1]
    float ice_freeze = 0.0f;         // [0, 1] freeze-in grip around submerged leg
    bool frozen_in_ice = false;      // true when held by refrozen ice
    float ice_pull_force_n = 0.0f;   // instantaneous pull/pry force on this frozen anchor
};

struct QuadWalkerDirtSegment {
    float dirt = 0.0f;
    float sand = 0.0f;
    float wetness = 0.0f;
};

struct QuadWalkerDirtState {
    static constexpr std::uint32_t kHullGridX = 12u;
    static constexpr std::uint32_t kHullGridZ = 24u;
    static constexpr std::size_t kHullCellCount = static_cast<std::size_t>(kHullGridX) * static_cast<std::size_t>(kHullGridZ);
    static constexpr float kHullMinX = -1.25f;
    static constexpr float kHullMaxX =  1.25f;
    static constexpr float kHullMinZ = -2.45f;
    static constexpr float kHullMaxZ =  2.45f;

    static constexpr float kLegMaxLocalY = 1.72f;
    // [leg: fl,fr,rl,rr][segment: hip,upper,lower,foot]
    std::array<std::array<QuadWalkerDirtSegment, 4>, 4> legs{};
    std::array<float, 4> leg_washed_height_m{}; // highest waterline reached per leg above foot sole (segment-local)
    std::array<float, 4> leg_live_sub_height_m{}; // live bent-leg height currently underwater (0 if out of water)
    std::array<float, 4> leg_wet_height_m{};      // active wet band top (collapses to live_sub when exposed dries)
    std::array<float, 4> leg_exposed_wetness{};   // wetness [0,1] of emerged zone (live_sub..wet_height]
    // Top-down hip/upper-leg submersion envelope (inverted-V crouch where hip < water < knee).
    // Values start at kLegMaxLocalY (1.72 = inactive) and decrease toward kneeLocalY (~1.1193)
    // as water climbs from hip down toward knee.
    std::array<float, 4> leg_upper_washed_start_y_m{kLegMaxLocalY, kLegMaxLocalY, kLegMaxLocalY, kLegMaxLocalY};
    std::array<float, 4> leg_upper_live_sub_start_y_m{kLegMaxLocalY, kLegMaxLocalY, kLegMaxLocalY, kLegMaxLocalY};
    std::array<float, 4> leg_upper_wet_start_y_m{kLegMaxLocalY, kLegMaxLocalY, kLegMaxLocalY, kLegMaxLocalY};
    std::array<float, 4> leg_upper_exposed_wetness{};
    // Dynamic packed snow clinging to legs/hips during snow wading and crouch (X).
    std::array<float, 4> leg_snow_pack{};        // packed snow intensity [0..1]
    std::array<float, 4> leg_snow_height_m{};    // bottom-up packed snow height [0..1.72 m]
    std::array<float, 4> leg_upper_snow_start_y_m{kLegMaxLocalY, kLegMaxLocalY, kLegMaxLocalY, kLegMaxLocalY};
    std::array<float, 4> leg_snow_travel_sign{1.0f, 1.0f, 1.0f, 1.0f}; // +1 forward plow, -1 reverse plow
    float leg_rain_wetness = 0.0f;                // uniform rainfall wetness on legs (separate from lagoon dunking)
    std::array<float, 4> leg_unwashed_dirt{};   // dirt above leg_washed_height_m (preserved when lower leg washes)
    std::array<float, 4> leg_unwashed_sand{};   // sand above leg_washed_height_m (preserved when lower leg washes)
    QuadWalkerDirtSegment chassis_lower{}; // belly/skirts/bumpers (y ~1.20-1.55 m)
    QuadWalkerDirtSegment chassis_upper{}; // upper hull/roof rack (y ~1.55-2.20 m)
    QuadWalkerDirtSegment chassis{};       // summary alias for HUD
    float chassis_rain_wetness = 0.0f;     // uniform rain wetness (strictly separate from lagoon waterline dunking)
    float chassis_washed_local_y_m = 0.0f; // highest torso-local Y reached by water (0 if never submerged)
    // Dynamic chassis snow splashes, lower-hull plow buildup & falling-snow dusting.
    float chassis_snow_splash = 0.0f;      // [0..1] lower-hull/bumper/skirt snow splash intensity
    float chassis_snow_height_m = 0.0f;    // persistent max hull-local height (starts ~1.28 m when active)
    float chassis_snow_fall_coat = 0.0f;   // [0..1] accumulated falling-snow dusting (even when parked)
    float chassis_snow_travel_sign = 1.0f; // smoothed +1 forward / -1 reverse plow bias
    // Per-(x,z) hull column waterline envelope anchored in rest-frame chassis-local space
    // so pitch/roll/crouch/stand-up never wets unsubmerged upper armor or slides the wet line.
    std::array<float, kHullCellCount> chassis_washed_y_xz{};
    std::array<float, kHullCellCount> chassis_wet_y_xz{};
    std::array<float, kHullCellCount> chassis_water_wetness_xz{};
};

struct QuadWalkerDirtInput {
    float dt = 1.0f / 60.0f;
    float horiz_speed_mps = 0.0f;
    float air_temperature_c = 10.0f;
    float rain_intensity = 0.0f;
    float snow_fall_rate = 0.0f;             // [0..1] active snowfall intensity (for chassis dusting)
    float chassis_snow_belly_depth_m = 0.0f; // live belly immersion into central snow ridge (m)
    float chassis_global_snow_depth_m = 0.0f;// global snow depth at chassis (for bare-ground shed gate)
    float chassis_belly_submersion_m = 0.0f;
    float chassis_upper_submersion_m = 0.0f;
    bool chassis_water_plane_valid = false;
    float chassis_water_level_y = 0.0f;
    std::array<float, 16> chassis_visual_world_matrix{};
    std::array<float, 4> sand_factor{};
    std::array<float, 4> snow_depth_m{};
    std::array<float, 4> water_submersion_m{};
    std::array<float, 4> upper_sub_start_y_m{
        QuadWalkerDirtState::kLegMaxLocalY,
        QuadWalkerDirtState::kLegMaxLocalY,
        QuadWalkerDirtState::kLegMaxLocalY,
        QuadWalkerDirtState::kLegMaxLocalY
    };
    std::array<float, 4> snow_leg_height_m{};    // bent-leg snow waterline height [0..1.72 m]
    std::array<float, 4> snow_upper_start_y_m{
        QuadWalkerDirtState::kLegMaxLocalY,
        QuadWalkerDirtState::kLegMaxLocalY,
        QuadWalkerDirtState::kLegMaxLocalY,
        QuadWalkerDirtState::kLegMaxLocalY
    };
    std::array<bool, 4> leg_is_leading{true, true, false, false};
    float travel_sign = 1.0f;                    // +1 forward (-Z), -1 reverse (+Z)
    bool crouch_in_snow = false;
    std::array<bool, 4> touchdown_event{};
    std::array<bool, 4> slip_event{};
    std::array<bool, 4> on_solid_ice{};
};

struct QuadWalkerMassProperties {
    float chassis_kg = 1760.0f;
    float hip_kg = 25.0f;
    float upper_kg = 65.0f;
    float lower_kg = 50.0f;
    float foot_kg = 20.0f;

    [[nodiscard]] constexpr float totalMassKg() const noexcept {
        return chassis_kg + 4.0f * (hip_kg + upper_kg + lower_kg + foot_kg);
    }
};

struct QuadWalkerCompositeMassState {
    float total_mass_kg = 2400.0f;
    std::array<float, 3> com_local_m{0.0f, 0.0f, 0.0f}; // relative to chassis center (0, 1.70, 0)
    std::array<float, 3> com_world_m{0.0f, 0.0f, 0.0f};
    std::array<float, 9> inertia_local_kg_m2{}; // row-major symmetric 3x3 about com_local_m
};

struct QuadWalkerBodyMotionState {
    // 6-DOF compliant state relative to physics chassis node center (0, 1.70, 0)
    std::array<float, 3> pos_offset_m{0.0f, 0.0f, 0.0f};
    std::array<float, 3> lin_vel_mps{0.0f, 0.0f, 0.0f};
    std::array<float, 3> rot_offset_rad{0.0f, 0.0f, 0.0f}; // (pitch_x, yaw_y, roll_z)
    std::array<float, 3> ang_vel_rad_s{0.0f, 0.0f, 0.0f};
    std::array<float, 4> foot_normal_forces_n{0.0f, 0.0f, 0.0f, 0.0f};
    QuadWalkerCompositeMassState composite_mass{};
    // Convenience aliases matching pos_offset_m[1], rot_offset_rad[0], rot_offset_rad[2].
    float heave_m = 0.0f;
    float pitch_rad = 0.0f;    // +pitch = nose up around local +X (-Z forward)
    float roll_rad = 0.0f;     // +roll = right side down around local -Z
};

struct QuadWalkerDiagnostics {
    bool valid = false;
    float gait_freq_hz = 0.0f;
    float stride_length_m = 0.0f;
    float step_height_m = 0.0f;
    int grounded_leg_count = 0;
    float horiz_speed_mps = 0.0f;
    float chassis_dirt = 0.0f;
    float ice_entrapment = 0.0f;
    bool belly_frozen_in_ice = false;
    QuadWalkerBodyMotionState body_motion{};
    std::array<QuadWalkerLegDiagnostics, 4> legs{};
    QuadWalkerDirtState dirt_state{};
};

struct QuadWalkerLegState {
    bool grounded = true;
    bool was_grounded = true;
    bool swinging = false;
    float suspension_length_m = 1.48f;
    float compression_norm = 0.5f;
    float spring_force_n = 0.0f;
    float swing_progress = 0.0f;
    float foot_vertical_vel_mps = 0.0f;
    float foot_horiz_speed_mps = 0.0f;
    std::array<float, 3> foot_world_sole{0.0f, 0.0f, 0.0f};
    std::array<float, 3> prev_foot_world_sole{0.0f, 0.0f, 0.0f};
    std::array<float, 2> foot_forward_xz{0.0f, -1.0f};
    std::array<float, 2> foot_right_xz{1.0f, 0.0f};
    std::array<float, 3> swing_start_sole{0.0f, 0.0f, 0.0f};
    std::array<float, 3> swing_target_sole{0.0f, 0.0f, 0.0f};
    std::array<float, 3> stance_anchor_sole{0.0f, 0.0f, 0.0f};
    float phase = 0.0f;
    float anchor_drift_m = 0.0f;
    std::array<float, 3> ground_normal{0.0f, 1.0f, 0.0f};
    std::array<float, 3> contact_point_world{0.0f, 0.0f, 0.0f};
    bool frozen_in_ice = false;
    std::array<float, 3> frozen_anchor_world_sole{0.0f, 0.0f, 0.0f};
    float ice_pull_force_n = 0.0f;
    float knee_world_y = 1.119272f;
    float hip_world_y = 1.4800f;
    QuadWalkerLegIkAngles ik{};
};

struct QuadWalkerFootEvent {
    std::uint8_t leg_index = 0;
    bool is_touchdown = false;
    bool is_liftoff = false;
    bool is_slip_smear = false;
    std::array<float, 3> foot_sole_world{0.0f, 0.0f, 0.0f};
    std::array<float, 3> prev_sole_world{0.0f, 0.0f, 0.0f};
    std::array<float, 2> foot_forward_xz{0.0f, -1.0f};
    std::array<float, 2> foot_right_xz{1.0f, 0.0f};
    std::array<float, 3> ground_normal{0.0f, 1.0f, 0.0f};
    float vertical_vel_mps = 0.0f;
    float horiz_speed_mps = 0.0f;
    float spring_force_n = 0.0f;
};

struct QuadWalkerLegWorldMatrices {
    std::array<float, 16> hip{};
    std::array<float, 16> upper{};
    std::array<float, 16> lower{};
    std::array<float, 16> foot{};
};

struct QuadWalkerRaycastHit {
    bool hit = false;
    std::array<float, 3> position{0.0f, 0.0f, 0.0f};
    std::array<float, 3> normal{0.0f, 1.0f, 0.0f};
    float distance_m = 0.0f;
};

struct QuadWalkerStepInput {
    std::array<float, 16> chassis_world_matrix{};
    std::array<float, 3> linear_velocity_world{0.0f, 0.0f, 0.0f};
    std::array<float, 3> angular_velocity_world{0.0f, 0.0f, 0.0f};
    float mass_kg = 2400.0f;
    float drive_input = 0.0f;     // [-1, +1]
    float steer_input = 0.0f;     // [-1 left, +1 right]
    float hand_brake_input = 0.0f;// [0, 1]
    bool low_range = false;       // L mode: 0.5x walking/turn speed
    std::array<float, 4> surface_stiffness{1.0f, 1.0f, 1.0f, 1.0f}; // 1.0=firm dirt, ~0.6=sand/mud
    std::array<bool, 4> on_ice{false, false, false, false};         // true on bare supporting ice
    float ice_hold_factor = 0.0f; // [0, 1] freeze-in resistance holding legs/belly in ice
    bool belly_frozen_hold = false; // true while refrozen ice locks crouched torso down
    std::array<bool, 4> leg_frozen{false, false, false, false};
    std::array<float, 4> leg_ice_freeze{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<bool, 4> leg_has_anchor{false, false, false, false};
    std::array<std::array<float, 3>, 4> leg_frozen_anchors{};
    bool belly_has_anchor = false;
    std::array<float, 3> belly_frozen_anchor{0.0f, 0.0f, 0.0f};
    float snow_leg_depth_m = 0.0f;    // average live leg immersion below snow top (m)
    float snow_belly_depth_m = 0.0f;  // live hull belly immersion into central snow ridge (m)
    float snow_ahead_depth_m = 0.0f;  // live uncleared snow depth ahead in travel direction (m)
    float snow_wetness = 0.0f;        // [0..1] snow wetness (wet snow adds plowing drag)
    float dt = 1.0f / 60.0f;
};

struct QuadWalkerStepOutput {
    std::array<std::array<float, 3>, 4> hip_forces_world{};
    std::array<std::array<float, 3>, 4> hip_world_positions{};
    std::array<float, 3> drive_force_world{0.0f, 0.0f, 0.0f};
    std::array<float, 3> stabilization_torque_world{0.0f, 0.0f, 0.0f};
    std::array<float, 3> yaw_torque_world{0.0f, 0.0f, 0.0f};
    std::array<float, 4> frozen_leg_pull_forces_n{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 3> free_pull_dir_world{0.0f, 0.0f, 0.0f};
    float free_pull_effort = 0.0f;
    float free_yaw_torque = 0.0f;
    float belly_break_pull_force_n = 0.0f;
    float snow_leg_plow_drag_n = 0.0f;
    float snow_belly_drag_n = 0.0f;
    std::array<float, 3> snow_drag_force_world{0.0f, 0.0f, 0.0f};
    int grounded_leg_count = 0;
    std::array<QuadWalkerFootEvent, 4> foot_events{};
    std::size_t foot_event_count = 0;
};

class QuadWalkerController {
public:
    using RaycastFn = std::function<QuadWalkerRaycastHit(
        const std::array<float, 3>& origin,
        const std::array<float, 3>& dirAndLen
    )>;

    QuadWalkerController() = default;

    void reset(const std::array<float, 16>& chassisWorldMatrix);

    [[nodiscard]] const QuadWalkerGeometry& geometry() const noexcept { return geom_; }
    [[nodiscard]] const QuadWalkerMassProperties& massProperties() const noexcept { return mass_props_; }
    [[nodiscard]] const std::array<QuadWalkerLegState, 4>& legs() const noexcept { return legs_; }
    [[nodiscard]] float gaitPhase() const noexcept { return gait_phase_; }
    [[nodiscard]] float currentForwardSpeedMps() const noexcept { return forward_speed_mps_; }
    [[nodiscard]] const QuadWalkerDiagnostics& diagnostics() const noexcept { return last_diag_; }
    [[nodiscard]] const QuadWalkerDirtState& dirtState() const noexcept { return dirt_state_; }
    [[nodiscard]] const QuadWalkerBodyMotionState& bodyMotion() const noexcept { return body_motion_; }
    void setCrouchRequested(bool crouched) noexcept { crouch_requested_ = crouched; }
    void toggleCrouch() noexcept { crouch_requested_ = !crouch_requested_; }
    [[nodiscard]] bool isCrouchRequested() const noexcept { return crouch_requested_; }
    [[nodiscard]] float crouchAmount() const noexcept { return crouch_amount_; }
    [[nodiscard]] float crouchDropMeters() const noexcept { return crouch_drop_m_; }

    /// Computes composite mass, world/local CoM, and 3x3 parallel-axis inertia tensor
    /// across chassis + all 16 solved leg segments.
    [[nodiscard]] static QuadWalkerCompositeMassState computeCompositeMassProperties(
        const std::array<float, 16>& chassisWorldMatrix,
        const std::array<QuadWalkerLegWorldMatrices, 4>& legMats,
        const QuadWalkerGeometry& geom = {},
        const QuadWalkerMassProperties& massProps = {}
    ) noexcept;

    /// Applies 6-DOF VMC torso compliance (posOffset, pitch, roll) to the physics chassis world matrix.
    [[nodiscard]] std::array<float, 16> applyBodyMotion(
        const std::array<float, 16>& chassisWorldMatrix
    ) const noexcept;

    /// Maps actual world water_level_y across a bent leg's (sole, ankle, knee, hip) world Y
    /// heights into segment-local leg height [0, 1.72 m] matching static_mesh.frag localLegY.
    [[nodiscard]] static float computeBentLegWaterlineHeightM(
        float waterLevelY,
        float soleWorldY,
        float kneeWorldY,
        float hipWorldY,
        float horizSpeedMps = 0.0f,
        const QuadWalkerGeometry& geom = {}
    ) noexcept;

    /// Maps top-down hip/upper-leg submersion during inverted-V crouch (hip < water < knee)
    /// into segment-local legAxisY start [kneeLocalY..hipLocalY], or kLegMaxLocalY (1.72) if dry.
    [[nodiscard]] static float computeBentLegUpperSubmersionStartYM(
        float waterLevelY,
        float kneeWorldY,
        float hipWorldY,
        const QuadWalkerGeometry& geom = {}
    ) noexcept;

    /// Updates per-segment dirt/sand/wetness accumulation and water wash-off.
    void updateDirt(const QuadWalkerDirtInput& input) noexcept;

    /// Analytical 2-bone IK solver for a single leg given ankle target in hip-yaw local space.
    [[nodiscard]] static QuadWalkerLegIkAngles solveLegIk(
        const QuadWalkerGeometry& geom,
        std::size_t legIndex,
        const std::array<float, 3>& ankleTargetInHipSpace
    ) noexcept;

    /// Computes world matrices for hip, upper, lower, and foot nodes for a given chassis matrix.
    [[nodiscard]] std::array<QuadWalkerLegWorldMatrices, 4> computeLegWorldMatrices(
        const std::array<float, 16>& chassisWorldMatrix
    ) const noexcept;

    /// Advances raycast suspension, diagonal trot gait, drive forces, and IK state.
    [[nodiscard]] QuadWalkerStepOutput step(
        const QuadWalkerStepInput& input,
        const RaycastFn& raycast
    );

private:
    QuadWalkerGeometry geom_{};
    QuadWalkerMassProperties mass_props_{};
    std::array<QuadWalkerLegState, 4> legs_{};
    QuadWalkerDiagnostics last_diag_{};
    QuadWalkerDirtState dirt_state_{};
    QuadWalkerBodyMotionState body_motion_{};
    std::array<float, 3> prev_lin_vel_world_{0.0f, 0.0f, 0.0f};
    std::array<float, 3> smooth_chassis_accel_world_{0.0f, 0.0f, 0.0f};
    std::array<float, 3> smooth_strain_force_world_{0.0f, 0.0f, 0.0f};
    float smooth_strain_yaw_torque_ = 0.0f;
    float gait_phase_ = 0.0f;
    float forward_speed_mps_ = 0.0f;
    bool crouch_requested_ = false;
    float crouch_amount_ = 0.0f;
    float crouch_drop_m_ = 0.0f;
    float crouch_max_drop_m_ = 0.88f;
    bool initialized_ = false;
};

} // namespace offroad::physics
