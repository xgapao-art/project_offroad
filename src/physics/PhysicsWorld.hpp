#pragma once

#include "assets/AssetModel.hpp"
#include "physics/QuadWalkerController.hpp"
#include "world/LagoonIceSystem.hpp"
#include "world/SnowAccumulationSystem.hpp"
#include "world/TerrainData.hpp"
#include "world/TireTrackSystem.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace offroad::physics {

struct PhysicsConfig {
    float fixed_timestep_seconds = 1.0f / 60.0f;
    float max_frame_delta_seconds = 0.25f;
    std::uint32_t max_substeps_per_frame = 8;
    std::array<float, 3> gravity{0.0f, -9.81f, 0.0f};
    bool start_paused = true;
};

struct ChassisBodyConfig {
    // Defender 90 sprung body collision proxy (cleared above tire contact for suspension travel).
    std::array<float, 3> half_extents{0.935f, 0.850f, 2.020f};
    // Box center Y in Defender root local space (0.30 m underbody clearance + 0.850 m half-height).
    float center_offset_y = 1.150f;
    // Center of mass Y in Defender root local space (lowered via OffsetCenterOfMassShape).
    float com_offset_y = 0.750f;
    float mass_kg = 1900.0f;
    float friction = 0.7f;
    float restitution = 0.0f;
    std::array<float, 3> initial_position{0.0f, 0.0f, 0.0f};
    /// Data-driven vehicle clearances in root local space (m), derived from GLB bumper/chassis meshes.
    float front_bumper_bottom_y = 0.360f;
    float rear_bumper_bottom_y = 0.320f;
    float underbody_clearance_m = 0.280f;
    float bumper_half_width_m = 0.875f;
    float rear_bumper_half_width_m = 0.0f;
    float front_bumper_z_offset_m = 1.970f;
    float rear_bumper_z_offset_m = 1.980f;
    /// Optional data-driven COL_* shapes extracted from a GLB asset (root space).
    /// When empty, falls back to the single BoxShape defined by half_extents / center_offset_y.
    std::vector<offroad::assets::AssetColliderPart> colliders;
};

struct WheelConfig {
    // Attachment point of suspension in vehicle root local space (m).
    // Neutral Defender hub is at Y=0.380 m; with ~0.29 m equilibrium length, attachment is Y=0.670 m.
    std::array<float, 3> attachment_position{0.0f, 0.670f, 0.0f};
    float radius = 0.389f;
    float width = 0.260f;
    float suspension_min_length = 0.12f;
    float suspension_max_length = 0.45f;
    float spring_frequency_hz = 1.50f;
    float spring_damping_ratio = 0.78f;
    float max_steer_angle_deg = 0.0f;
    float max_brake_torque_nm = 1800.0f;
    float max_hand_brake_torque_nm = 0.0f;
};

struct VehicleSuspensionConfig {
    ChassisBodyConfig chassis{};
    std::array<WheelConfig, 4> wheels{{
        {{-0.760f, 0.670f, -1.180f}, 0.389f, 0.260f, 0.12f, 0.45f, 1.50f, 0.78f, 30.0f, 1800.0f, 0.0f},    // Front-Left
        {{+0.760f, 0.670f, -1.180f}, 0.389f, 0.260f, 0.12f, 0.45f, 1.50f, 0.78f, 30.0f, 1800.0f, 0.0f},    // Front-Right
        {{-0.760f, 0.670f, +1.180f}, 0.389f, 0.260f, 0.12f, 0.45f, 1.50f, 0.78f, 0.0f,  1800.0f, 3500.0f}, // Rear-Left
        {{+0.760f, 0.670f, +1.180f}, 0.389f, 0.260f, 0.12f, 0.45f, 1.50f, 0.78f, 0.0f,  1800.0f, 3500.0f}  // Rear-Right
    }};
    /// Maximum rate at which normalized steering input [-1, +1] moves away from neutral per second.
    float steering_rise_rate_per_sec = 1.5f;
    /// Maximum rate at which normalized steering input [-1, +1] returns toward neutral per second.
    float steering_return_rate_per_sec = 2.0f;
    /// Speed (m/s) below which full steering angle is available.
    float steering_full_authority_speed_mps = 2.0f;
    /// Speed (m/s) at which steering authority reaches steering_high_speed_scale.
    float steering_high_speed_mps = 16.0f;
    /// Minimum steering scale factor at or above steering_high_speed_mps.
    float steering_high_speed_scale = 0.20f;
    /// Front and rear anti-roll bar stiffness (N/m); 0 disables.
    float front_anti_roll_bar_stiffness_nm = 3200.0f;
    float rear_anti_roll_bar_stiffness_nm = 2600.0f;
    /// Engine peak torque (Nm) for low-speed off-road propulsion.
    float engine_max_torque_nm = 360.0f;
    float engine_min_rpm = 900.0f;
    float engine_max_rpm = 4500.0f;
    float shift_up_rpm = 3400.0f;
    float shift_down_rpm = 1400.0f;
    float base_first_gear_ratio = 3.50f;
    float base_reverse_gear_ratio = -3.60f;
    std::array<float, 5> forward_gear_ratios{3.50f, 2.20f, 1.45f, 1.00f, 0.78f};
    float wheel_inertia = 2.5f;
    std::uint8_t tread_profile_id = 0;
    /// Reverse throttle cap [0, 1] for controlled reverse speed.
    float reverse_throttle_scale = 0.55f;
    /// Rate at which throttle ramps up per second.
    float throttle_rise_rate_per_sec = 2.5f;
    /// Rate at which throttle releases per second.
    float throttle_release_rate_per_sec = 4.0f;
    /// Rate at which brake input ramps per second.
    float brake_rate_per_sec = 5.0f;
    /// Opposite-direction speed threshold (m/s) above which W/S brakes before reversing direction.
    float direction_switch_speed_threshold_mps = 0.4f;
    /// Pre-simulation manual placement translation speed in metres per second.
    float pre_simulation_move_speed_mps = 6.0f;
    /// Pre-simulation manual placement yaw rotation speed in degrees per second.
    float pre_simulation_yaw_speed_deg_per_sec = 90.0f;
    /// Tire-terrain rolling resistance coefficient (F_rr = C_rr * F_normal).
    float rolling_resistance_coeff = 0.045f;
    /// Speed (m/s) below which rolling resistance ramps smoothly to zero to avoid static jitter.
    float rolling_resistance_blend_speed_mps = 0.15f;
    /// Two-axis articulated frame configuration (e.g., Kirovets K-700).
    bool is_articulated = false;
    float max_articulation_steer_deg = 35.0f;
    float max_articulation_roll_deg = 16.0f;
    float hinge_y_m = 0.80f;
    /// Tracked vehicle configuration (e.g., MT-LB using Jolt TrackedVehicleController).
    bool is_tracked = false;
    float track_gauge_half_x_m = 1.25f;
    float track_width_m = 0.35f;
    float track_contact_length_m = 3.70f;
    float track_uv_repeats_per_m = 2.29545f;
    float track_sprocket_radius_m = 0.275f;
    float track_idler_radius_m = 0.255f;
    float track_wheel_equilibrium_sag_m = 0.30f;
    std::array<std::array<float, 3>, 12> track_wheel_positions{};
    /// Hybrid four-legged robotic walker (e.g., quad_walker.glb).
    bool is_walker = false;
};

struct PhysicsStepResult {
    std::uint32_t substeps_executed = 0;
    float clamped_delta_seconds = 0.0f;
    bool step_succeeded = true;
};

struct WheelTelemetry {
    const char* label = "";
    float suspension_length_m = 0.0f;
    float compression_norm = 0.0f;
    float suspension_velocity_mps = 0.0f;
    float spring_force_n = 0.0f;
    float steer_angle_deg = 0.0f;
    float angular_velocity_rad_s = 0.0f;
    float longitudinal_slip = 0.0f;
    float lateral_slip_deg = 0.0f;
    float sand_factor = 0.0f;
    float snow_depth_m = 0.0f;
    float wheel_sinkage_m = 0.0f;
    float wheel_dig_rate_mps = 0.0f;
    float wheel_belly_unload = 0.0f;
    float longitudinal_force_n = 0.0f;
    bool has_contact = false;
    bool frozen_in_ice = false;
    std::array<float, 3> contact_point_world{0.0f, 0.0f, 0.0f};
    std::array<float, 3> contact_normal_world{0.0f, 1.0f, 0.0f};
    std::array<float, 3> contact_longitudinal_world{0.0f, 0.0f, -1.0f};
    std::array<float, 3> contact_lateral_world{1.0f, 0.0f, 0.0f};
};

struct TerrainSlopeEstimate {
    bool longitudinal_valid = false;
    bool lateral_valid = false;
    /// Longitudinal terrain slope in degrees (+ = uphill ahead, - = downhill ahead).
    float longitudinal_deg = 0.0f;
    /// Lateral terrain slope in degrees (+ = slopes down to right, - = slopes down to left).
    float lateral_deg = 0.0f;
};

struct WaterPhysicsConfig {
    bool enabled = false;
    float water_level_y = -0.25f;
    float world_min_x = -50.0f;
    float world_min_z = -12.0f;
    float world_size_x = 64.0f;
    float world_size_z = 64.0f;
    float max_buoyancy_weight_fraction = 0.28f;
    float buoyancy_scale = 1.0f;
    float linear_drag = 380.0f;
    float quadratic_drag = 650.0f;
    float angular_drag = 1400.0f;
    float wheel_drag = 220.0f;
    float max_buoyancy_accel = 25.0f;
};

struct WaterWheelInteraction {
    std::array<float, 3> world_pos{0.0f, 0.0f, 0.0f};
    std::array<float, 2> velocity_xz{0.0f, 0.0f};
    float submersion = 0.0f;
    float speed_mps = 0.0f;
};

struct WaterInteractionSample {
    bool valid = false;
    std::array<float, 2> chassis_center_xz{0.0f, 0.0f};
    float chassis_submersion = 0.0f;
    float chassis_speed_mps = 0.0f;
    float total_buoyancy_force_n = 0.0f;
    std::array<WaterWheelInteraction, 4> wheels{};
};

struct ForceBudgetTelemetry {
    float tire_drive_force_n = 0.0f;
    float gravity_parallel_n = 0.0f;
    float sand_rolling_drag_n = 0.0f;
    float rut_wall_drag_n = 0.0f;
    float belly_drag_n = 0.0f;
    float plow_drag_n = 0.0f;
    float water_drag_n = 0.0f;
};

static constexpr std::size_t kMaxDamageImpacts = 8;

struct DamageImpactSlot {
    std::array<float, 3> local_pos{0.0f, 0.0f, 0.0f};
    float radius_m = 0.0f;
    std::array<float, 3> local_inward_dir{0.0f, 0.0f, 1.0f};
    float strength = 0.0f;
};

struct WheelDamageState {
    float health = 1.0f;
    float tire_deflation = 0.0f;
    float bent_camber_rad = 0.0f;
    float bent_toe_rad = 0.0f;
};

struct VehicleDamageState {
    std::uint32_t impact_count = 0;
    std::array<DamageImpactSlot, kMaxDamageImpacts> impacts{};
    float zone_front = 0.0f;
    float zone_rear = 0.0f;
    float zone_left = 0.0f;
    float zone_right = 0.0f;
    std::array<WheelDamageState, 4> wheels{};
    std::array<float, 2> track_damage{0.0f, 0.0f};
    float engine_health = 1.0f;
    bool engine_disabled = false;
    bool front_wheels_jammed = false;

    [[nodiscard]] float maxImpactStrength() const noexcept {
        float m = 0.0f;
        for (const auto& s : impacts) {
            if (s.strength > m) {
                m = s.strength;
            }
        }
        return m;
    }
};

struct VehicleTelemetry {
    bool valid = false;
    std::array<WheelTelemetry, 4> wheels{};
    float steering_input = 0.0f;
    float throttle_input = 0.0f;
    float brake_input = 0.0f;
    float hand_brake_input = 0.0f;
    bool brake_lights_on = false;
    bool reverse_lights_on = false;
    bool low_range_enabled = false;
    bool four_wheel_drive_enabled = false;
    bool diff_locks_enabled = false;
    int current_gear = 0;
    float engine_rpm = 0.0f;
    float chassis_speed_mps = 0.0f;
    float chassis_vertical_velocity_mps = 0.0f;
    /// Vehicle pitch in degrees (+ = nose up, - = nose down).
    float chassis_pitch_deg = 0.0f;
    /// Vehicle roll in degrees (+ = right side down, - = left side down).
    float chassis_roll_deg = 0.0f;
    /// Roll angular velocity around vehicle forward (-Z) axis in deg/s (+ = rolling right).
    float roll_angular_velocity_deg_s = 0.0f;
    /// Lateral acceleration along vehicle right (+X) axis in m/s^2 and g.
    float lateral_acceleration_mps2 = 0.0f;
    float lateral_acceleration_g = 0.0f;
    bool com_height_valid = false;
    float com_height_above_ground_m = 0.0f;
    bool actively_plowing_snow = false;
    bool reverse_plowing_snow = false;
    bool underbody_stuck_in_snow = false;
    float bumper_snow_pile_m3 = 0.0f;
    float bumper_cutting_depth_m = 0.0f;
    float bumper_spray_speed_mps = 0.0f;
    std::array<float, 3> bumper_corner_left_world{0.0f, 0.0f, 0.0f};
    std::array<float, 3> bumper_corner_right_world{0.0f, 0.0f, 0.0f};
    std::array<float, 3> bumper_spray_dir_left_xz{-0.85f, 0.0f, -0.52f};
    std::array<float, 3> bumper_spray_dir_right_xz{0.85f, 0.0f, -0.52f};
    TerrainSlopeEstimate terrain_slope{};
    ForceBudgetTelemetry force_budget{};
    bool is_articulated = false;
    float articulation_yaw_deg = 0.0f;
    float articulation_roll_deg = 0.0f;
    std::array<float, 16> rear_frame_world_matrix{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
    bool is_tracked = false;
    std::uint32_t track_wheel_count = 0;
    std::array<float, 2> track_linear_vel_mps{0.0f, 0.0f};
    std::array<float, 2> track_scroll_dist_m{0.0f, 0.0f};
    VehicleDamageState damage{};
    std::array<float, 2> track_ratio{1.0f, 1.0f};
    std::array<float, 12> track_wheel_length_m{};
    std::array<float, 12> track_wheel_compression{};
    std::array<float, 12> track_wheel_force_n{};
    std::array<bool, 12> track_wheel_contact{};
};

struct DrivetrainState {
    bool four_wheel_drive = false;
    bool diff_locks_enabled = false;
    float front_torque_ratio = 0.0f;
    float rear_torque_ratio = 1.0f;
    float center_limited_slip_ratio = std::numeric_limits<float>::max();
    float front_limited_slip_ratio = std::numeric_limits<float>::max();
    float rear_limited_slip_ratio = std::numeric_limits<float>::max();
};

enum class DestructibleTreeState : std::uint8_t {
    Standing = 0,
    Bending = 1,
    Falling = 2,
    Downed = 3,
    Despawning = 4,
    Removed = 5
};

struct DestructibleTreeConfig {
    std::vector<offroad::assets::AssetColliderPart> colliders;
    std::array<float, 3> world_position{0.0f, 0.0f, 0.0f};
    float yaw_rad = 0.0f;
    float mass_kg = 240.0f;
    float com_height_m = 1.35f;
    float crown_height_m = 2.60f;
    float friction = 0.72f;
    float restitution = 0.03f;
    float min_bend_impulse_ns = 3200.0f;
    float uproot_impulse_ns = 14000.0f;
    float root_yield_force_n = 8800.0f;
};

struct DestructibleTreePose {
    DestructibleTreeState state = DestructibleTreeState::Standing;
    float root_integrity = 1.0f;
    float bend_angle_rad = 0.0f;
    float bend_angular_vel_rad_s = 0.0f;
    float permanent_lean_rad = 0.0f;
    float fade_alpha = 1.0f;
    float sink_offset_m = 0.0f;
    bool has_collision_body = true;
    bool collision_enabled = true;
    std::array<float, 3> last_push_dir_xz{0.0f, 0.0f, -1.0f};
    std::array<float, 3> world_position{0.0f, 0.0f, 0.0f};
    std::array<float, 16> model_matrix{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
};

struct TreeUprootEvent {
    std::size_t tree_index = 0;
    std::array<float, 3> base_position{0.0f, 0.0f, 0.0f};
    std::array<float, 3> crown_position{0.0f, 0.0f, 0.0f};
    std::array<float, 3> push_dir_xz{0.0f, 0.0f, -1.0f};
    float yaw_rad = 0.0f;
    float initial_bend_angle_rad = 0.0f;
    float initial_tip_angular_vel_rad_s = 0.0f;
    float impact_impulse_ns = 0.0f;
    float uproot_impulse_ns = 14000.0f;
    float impact_height_local_m = 0.65f;
    float impact_speed_mps = 0.0f;
    bool instant_impact = false;
};

struct TreeImpactLeafBurstEvent {
    std::size_t tree_index = 0;
    std::array<float, 3> push_dir_xz{0.0f, 0.0f, -1.0f};
    float impact_speed_mps = 0.0f;
    float horiz_impulse_ns = 0.0f;
};

/// Computes approximate longitudinal and lateral terrain slope from per-wheel contact normals.
[[nodiscard]]
TerrainSlopeEstimate computeTerrainSlopeFromContacts(
    const std::array<WheelTelemetry, 4>& wheels,
    const std::array<float, 3>& chassisForwardWorld
) noexcept;

/// Encapsulates Jolt Physics lifecycle, static terrain collision, and dynamic vehicle chassis body.
/// Uses SI units (metres, kilograms, seconds) and column-major 4x4 transforms matching the renderer.
class PhysicsWorld {
public:
    [[nodiscard]]
    static std::optional<PhysicsWorld> create(
        const PhysicsConfig& config,
        std::string& error
    );

    ~PhysicsWorld();

    PhysicsWorld(const PhysicsWorld&) = delete;
    PhysicsWorld& operator=(const PhysicsWorld&) = delete;

    PhysicsWorld(PhysicsWorld&& other) noexcept;
    PhysicsWorld& operator=(PhysicsWorld&& other) noexcept;

    [[nodiscard]]
    bool createTerrainCollider(
        const offroad::world::TerrainData& terrain,
        std::string& error
    );

    [[nodiscard]]
    bool createChassisBody(
        const ChassisBodyConfig& config,
        std::string& error
    );

    [[nodiscard]]
    bool createSuspendedVehicle(
        const VehicleSuspensionConfig& config,
        std::string& error
    );

    bool teleportVehicleTo(
        const std::array<float, 3>& position,
        float yawRad
    ) noexcept;

    [[nodiscard]]
    bool createStaticPropCollider(
        const std::vector<offroad::assets::AssetColliderPart>& colliders,
        const std::array<float, 3>& worldPosition,
        const std::array<float, 4>& worldRotationQuat,
        std::string& error,
        float friction = 0.7f,
        float restitution = 0.0f
    );

    void clearStaticPropColliders() noexcept;

    [[nodiscard]]
    std::size_t staticPropColliderCount() const noexcept;

    [[nodiscard]]
    std::optional<std::size_t> createDestructibleTree(
        const DestructibleTreeConfig& config,
        std::string& error
    );

    void clearDestructibleTrees() noexcept;

    [[nodiscard]]
    std::size_t destructibleTreeCount() const noexcept;

    [[nodiscard]]
    std::vector<DestructibleTreePose> destructibleTreePoses() const;

    [[nodiscard]]
    std::vector<TreeUprootEvent> consumeTreeUprootEvents();

    [[nodiscard]]
    std::vector<TreeImpactLeafBurstEvent> consumeTreeImpactLeafBurstEvents();

    [[nodiscard]]
    std::array<float, 3> lastWheelDriveForceXZ() const noexcept;

    /// Casts a ray through the physics scene and returns true if any body is hit,
    /// outputting normalized hit fraction in [0, 1].
    [[nodiscard]]
    bool raycast(
        const std::array<float, 3>& origin,
        const std::array<float, 3>& directionAndLength,
        float& outFraction
    ) const noexcept;

    /// Advances simulation using a fixed timestep accumulator, clamping frameDeltaSeconds
    /// and capping substeps per frame to handle frame-time spikes safely.
    PhysicsStepResult stepFrame(float frameDeltaSeconds);

    /// Executes a single fixed physics step of duration `dt` seconds.
    [[nodiscard]]
    bool stepFixed(float dt);

    void setPaused(bool paused) noexcept;
    void togglePaused() noexcept;

    [[nodiscard]]
    bool isPaused() const noexcept;

    /// Sets desired normalized steering input in [-1, +1] (-1 = left, +1 = right, 0 = neutral).
    void setSteeringTarget(float targetRightInput) noexcept;

    [[nodiscard]]
    float steeringInput() const noexcept;

    /// Sets desired drive input in [-1, +1] (+1 = forward W, -1 = brake/reverse S, 0 = coast).
    void setDriveTarget(float targetDriveInput) noexcept;

    [[nodiscard]]
    float throttleInput() const noexcept;

    [[nodiscard]]
    float brakeInput() const noexcept;

    /// Sets desired handbrake input in [0, 1] (applied to rear wheels when simulation is running).
    void setHandBrakeTarget(float targetHandBrakeInput) noexcept;
    void toggleHandBrake() noexcept;

    [[nodiscard]]
    float handBrakeInput() const noexcept;

    void setLowRange(bool enabled) noexcept;
    void toggleLowRange() noexcept;

    [[nodiscard]]
    bool isLowRange() const noexcept;

    void setFourWheelDrive(bool enabled) noexcept;
    void toggleFourWheelDrive() noexcept;

    [[nodiscard]]
    bool isFourWheelDrive() const noexcept;

    void setDiffLocks(bool enabled) noexcept;
    void toggleDiffLocks() noexcept;

    [[nodiscard]]
    bool isDiffLocksEnabled() const noexcept;

    [[nodiscard]]
    DrivetrainState drivetrainState() const noexcept;

    [[nodiscard]]
    bool hasStartedSimulation() const noexcept;

    [[nodiscard]]
    bool isPlacementModeActive() const noexcept;

    void setPlacementModeActive(bool active) noexcept;
    void togglePlacementMode() noexcept;

    /// Translates the vehicle chassis and constraint in world space before the first simulation start.
    /// Returns false if simulation has already started, is not paused, or placement mode is inactive.
    [[nodiscard]]
    bool translateVehiclePreSimulation(const std::array<float, 3>& deltaMeters) noexcept;

    /// Rotates the vehicle around the world vertical (+Y) axis before the first simulation start.
    /// Positive deltaYawRadians rotates left; negative rotates right.
    [[nodiscard]]
    bool rotateVehicleYawPreSimulation(float deltaYawRadians) noexcept;

    [[nodiscard]]
    float preSimulationMoveSpeedMps() const noexcept;

    [[nodiscard]]
    float preSimulationYawSpeedDegPerSec() const noexcept;

    /// Resets the runtime vehicle and simulation state to the initial startup configuration.
    [[nodiscard]]
    bool resetScene(std::string& error);

    /// Recovers the vehicle in place (preserving X/Z and yaw), righting it if flipped,
    /// lifting tire bottoms 0.50 m above terrain, clearing wheel sand sinkage, and dropping under gravity.
    void recoverVehicleInPlace() noexcept;
    void resetVehicleDamage() noexcept;
    [[nodiscard]] VehicleDamageState vehicleDamageState() const noexcept;

    /// Sets chassis orientation directly (Euler pitch, yaw, roll in radians) for unit testing.
    void setChassisRotationEulerForTest(float pitchRad, float yawRad, float rollRad) noexcept;

    [[nodiscard]]
    bool hasTerrainCollider() const noexcept;

    [[nodiscard]]
    bool hasChassisBody() const noexcept;

    [[nodiscard]]
    bool hasVehicleConstraint() const noexcept;

    [[nodiscard]]
    std::size_t wheelCount() const noexcept;

    [[nodiscard]]
    std::array<float, 16> chassisWorldMatrix() const noexcept;

    [[nodiscard]]
    std::array<float, 16> rearChassisWorldMatrix() const noexcept;

    [[nodiscard]]
    std::array<float, 16> wheelWorldMatrix(std::size_t wheelIndex) const noexcept;

    /// Interpolation fraction alpha in [0, 1] between previous and current fixed physics states.
    [[nodiscard]]
    float interpolationAlpha() const noexcept;

    [[nodiscard]]
    std::array<float, 16> interpolatedChassisWorldMatrix() const noexcept;

    [[nodiscard]]
    std::array<float, 16> interpolatedRearChassisWorldMatrix() const noexcept;

    [[nodiscard]]
    std::array<float, 3> interpolatedChassisPosition() const noexcept;

    [[nodiscard]]
    std::array<float, 3> interpolatedChassisForward() const noexcept;

    [[nodiscard]]
    std::array<float, 16> interpolatedWheelWorldMatrix(std::size_t wheelIndex) const noexcept;

    [[nodiscard]]
    bool isWalkerVehicle() const noexcept;

    [[nodiscard]]
    std::array<float, 16> interpolatedWalkerChassisVisualMatrix() const noexcept;

    [[nodiscard]]
    std::array<QuadWalkerLegWorldMatrices, 4> interpolatedWalkerLegWorldMatrices() const noexcept;

    [[nodiscard]]
    std::vector<QuadWalkerFootEvent> consumeWalkerFootEvents();

    [[nodiscard]]
    QuadWalkerDiagnostics walkerDiagnostics() const noexcept;

    void setWalkerWeather(float airTempC, float rainIntensity, float snowFallRate = 0.0f) noexcept;

    void setWalkerCrouch(bool crouched) noexcept;
    void toggleWalkerCrouch() noexcept;
    [[nodiscard]] bool isWalkerCrouched() const noexcept;

    [[nodiscard]]
    bool wheelHasContact(std::size_t wheelIndex) const noexcept;

    [[nodiscard]]
    float wheelSuspensionLength(std::size_t wheelIndex) const noexcept;

    [[nodiscard]]
    VehicleTelemetry vehicleTelemetry() const noexcept;

    void setTireTrackSystem(offroad::world::TireTrackSystem* trackSystem) noexcept;

    void setWaterPhysicsConfig(const WaterPhysicsConfig& config) noexcept;

    [[nodiscard]]
    const WaterPhysicsConfig& waterPhysicsConfig() const noexcept;

    [[nodiscard]]
    WaterInteractionSample waterInteractionSample() const noexcept;

    void setLagoonIceSystem(offroad::world::LagoonIceSystem* iceSystem) noexcept;

    void setSnowAccumulationSystem(offroad::world::SnowAccumulationSystem* snowSystem) noexcept;

    [[nodiscard]]
    bool isWheelOnIce(std::size_t wheelIndex) const noexcept;

    [[nodiscard]]
    float iceEntrapment() const noexcept;

    [[nodiscard]]
    bool consumeIceBreakImpulseXZ(std::array<float, 2>& outXZ) noexcept;

    [[nodiscard]]
    std::array<offroad::world::WheelContactSample, 4> wheelContactSamples() const noexcept;

    [[nodiscard]]
    std::array<float, 3> chassisPosition() const noexcept;

    [[nodiscard]]
    std::array<float, 3> chassisLinearVelocity() const noexcept;

    [[nodiscard]]
    std::array<float, 3> chassisCenterOfMassWorld() const noexcept;

    [[nodiscard]]
    std::array<float, 3> chassisCenterOfMassLocal() const noexcept;

    [[nodiscard]]
    std::array<float, 6> chassisWorldBoundsMinMax() const noexcept;

    [[nodiscard]]
    float chassisMassKg() const noexcept;

    [[nodiscard]]
    std::array<float, 3> chassisPrincipalInertia() const noexcept;

    [[nodiscard]]
    bool isChassisActive() const noexcept;

    [[nodiscard]]
    float accumulatorSeconds() const noexcept;

    [[nodiscard]]
    const PhysicsConfig& config() const noexcept;

private:
    struct Impl;
    explicit PhysicsWorld(std::unique_ptr<Impl> impl) noexcept;

    std::unique_ptr<Impl> impl_;
};

} // namespace offroad::physics
