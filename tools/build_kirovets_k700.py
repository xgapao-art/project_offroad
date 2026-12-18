#!/usr/bin/env python3
"""
Procedural Blender 5.x build script for the Kirovets K-700 articulated 4x4 tractor.
Outputs:
  - assets/vehicles/kirovets_k700.blend
  - assets/vehicles/kirovets_k700.glb

Run:
  blender --background --python tools/build_kirovets_k700.py
"""

import math
import os
import sys
import bpy
import bmesh
from mathutils import Matrix, Vector, Euler
import numpy as np


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUT_DIR = os.path.join(PROJECT_ROOT, "assets", "vehicles")
BLEND_PATH = os.path.join(OUT_DIR, "kirovets_k700.blend")
GLB_PATH = os.path.join(OUT_DIR, "kirovets_k700.glb")


# ---------------------------------------------------------------------------
# Kirovets K-700 Real-World Dimensions (Blender Z-up: +Y=Forward, +X=Right, +Z=Up)
# ---------------------------------------------------------------------------
WHEELBASE = 3.05          # front-to-rear axle distance
TRACK_WIDTH = 1.91        # left-to-right wheel center distance
AXLE_HALF_Y = WHEELBASE * 0.5   # 1.525 m
TRACK_HALF_X = TRACK_WIDTH * 0.5 # 0.955 m
WHEEL_RADIUS = 0.80       # 1.60 m outer diameter (lug tips at Z=0.0)
WHEEL_WIDTH = 0.58        # tire width
RIM_RADIUS = 0.41
CLEARANCE_Z = 0.44        # underbody ground clearance


# ---------------------------------------------------------------------------
# Scene Cleanup
# ---------------------------------------------------------------------------
def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for col in list(bpy.data.collections):
        bpy.data.collections.remove(col)


# ---------------------------------------------------------------------------
# Procedural PBR Texture Generation (1024x1024 / 512x512, packed in .blend/.glb)
# ---------------------------------------------------------------------------
def _fbm_noise(size, seed=42, octaves=4):
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    for o in range(octaves):
        grid_res = max(4, size // (2 ** (octaves - o + 1)))
        coarse = rng.random((grid_res, grid_res), dtype=np.float32)
        # Tile-friendly bilinear upsample
        ys = np.linspace(0, grid_res, size, endpoint=False)
        xs = np.linspace(0, grid_res, size, endpoint=False)
        y0 = np.floor(ys).astype(np.int32) % grid_res
        x0 = np.floor(xs).astype(np.int32) % grid_res
        y1 = (y0 + 1) % grid_res
        x1 = (x0 + 1) % grid_res
        fy = (ys - np.floor(ys))[:, None]
        fx = (xs - np.floor(xs))[None, :]
        c00 = coarse[np.ix_(y0, x0)]
        c10 = coarse[np.ix_(y0, x1)]
        c01 = coarse[np.ix_(y1, x0)]
        c11 = coarse[np.ix_(y1, x1)]
        interp = (c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy
        acc += interp * amp
        norm += amp
        amp *= 0.5
    return acc / max(norm, 1e-6)


def _height_to_normal(height, strength=1.5):
    h, w = height.shape
    dx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    dy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(height)
    length = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx /= length
    ny /= length
    nz /= length
    r = np.clip(nx * 0.5 + 0.5, 0.0, 1.0)
    g = np.clip(ny * 0.5 + 0.5, 0.0, 1.0)
    b = np.clip(nz * 0.5 + 0.5, 0.0, 1.0)
    return r, g, b


def _make_blender_image(name, rgba_float, colorspace="sRGB"):
    h, w, _ = rgba_float.shape
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=True, float_buffer=False)
    # Blender expects bottom-to-top flat RGBA float list
    flipped = np.flipud(rgba_float).astype(np.float32)
    img.pixels.foreach_set(flipped.ravel())
    img.update()
    tmp_path = os.path.join("/tmp", f"k700_{name}.png")
    img.filepath_raw = tmp_path
    img.file_format = 'PNG'
    img.save()
    img.pack()
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    img.colorspace_settings.name = colorspace
    return img


def generate_pbr_textures(name_prefix, size, base_rgb, color_var, rough_range, metallic_val,
                          normal_strength=1.2, seed=101, streaks=False):
    n1 = _fbm_noise(size, seed=seed, octaves=5)
    n2 = _fbm_noise(size, seed=seed + 77, octaves=3)
    if streaks:
        # Subtle directional wear / mud streaks
        streak = np.repeat(_fbm_noise(size, seed=seed + 33, octaves=3)[:, :1], size, axis=1)
        n1 = 0.65 * n1 + 0.35 * streak

    # Albedo (sRGB)
    albedo = np.zeros((size, size, 4), dtype=np.float32)
    dirt_mask = np.clip((n1 - 0.52) * 2.2, 0.0, 1.0)
    for c in range(3):
        val = base_rgb[c] + (n1 - 0.5) * color_var - dirt_mask * 0.06
        albedo[:, :, c] = np.clip(val, 0.01, 0.99)
    albedo[:, :, 3] = 1.0
    img_albedo = _make_blender_image(f"{name_prefix}_albedo", albedo, colorspace="sRGB")

    # Metallic-Roughness (glTF: G = roughness, B = metallic)
    r_min, r_max = rough_range
    rough = np.clip(r_min + (r_max - r_min) * (0.6 * n1 + 0.4 * n2), 0.02, 0.99)
    metal = np.full((size, size), metallic_val, dtype=np.float32)
    mr = np.zeros((size, size, 4), dtype=np.float32)
    mr[:, :, 0] = 1.0
    mr[:, :, 1] = rough
    mr[:, :, 2] = metal
    mr[:, :, 3] = 1.0
    img_mr = _make_blender_image(f"{name_prefix}_mr", mr, colorspace="Non-Color")

    # Normal map (Linear)
    nr, ng, nb = _height_to_normal(n1 * 0.6 + n2 * 0.4, strength=normal_strength)
    norm = np.zeros((size, size, 4), dtype=np.float32)
    norm[:, :, 0] = nr
    norm[:, :, 1] = ng
    norm[:, :, 2] = nb
    norm[:, :, 3] = 1.0
    img_norm = _make_blender_image(f"{name_prefix}_normal", norm, colorspace="Non-Color")

    return img_albedo, img_mr, img_norm


def create_textured_pbr_material(name, size, base_rgb, color_var, rough_range, metallic_val,
                                 normal_strength=1.2, seed=101, streaks=False):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    img_albedo, img_mr, img_norm = generate_pbr_textures(
        name, size, base_rgb, color_var, rough_range, metallic_val,
        normal_strength=normal_strength, seed=seed, streaks=streaks
    )

    tex_col = nt.nodes.new("ShaderNodeTexImage")
    tex_col.image = img_albedo
    nt.links.new(tex_col.outputs["Color"], bsdf.inputs["Base Color"])

    tex_mr = nt.nodes.new("ShaderNodeTexImage")
    tex_mr.image = img_mr
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(tex_mr.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    tex_norm = nt.nodes.new("ShaderNodeTexImage")
    tex_norm.image = img_norm
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = 0.75
    nt.links.new(tex_norm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def create_simple_pbr_material(name, base_rgba, metallic, roughness, emission_rgba=None, emission_strength=0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = base_rgba
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission_rgba is not None and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = emission_rgba
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def build_materials():
    mats = {}
    # Classic Kirovets K-700 weathered ochre/yellow (#C9971F - #D4A42B in sRGB -> ~0.58, 0.32, 0.02 linear)
    mats["yellow"] = create_textured_pbr_material(
        "Mat_Body_Yellow", 1024,
        base_rgb=(0.81, 0.62, 0.14), color_var=0.09,
        rough_range=(0.38, 0.52), metallic_val=0.08,
        normal_strength=1.1, seed=11, streaks=True
    )
    # Heavy charcoal/black steel for frame, articulation hinge, grille, exhaust, hitch, hubs
    mats["dark"] = create_textured_pbr_material(
        "Mat_Dark_Chassis", 1024,
        base_rgb=(0.14, 0.145, 0.155), color_var=0.05,
        rough_range=(0.55, 0.72), metallic_val=0.55,
        normal_strength=1.6, seed=22, streaks=True
    )
    # Vulcanized deep-lug tire rubber (~#1A1A1D)
    mats["tire"] = create_textured_pbr_material(
        "Mat_Tire_Rubber", 1024,
        base_rgb=(0.105, 0.105, 0.115), color_var=0.04,
        rough_range=(0.82, 0.92), metallic_val=0.0,
        normal_strength=2.2, seed=33, streaks=False
    )
    # Dark tinted cab glass
    mats["glass"] = create_simple_pbr_material(
        "Mat_Cab_Glass", (0.025, 0.035, 0.042, 1.0), metallic=0.12, roughness=0.08
    )
    # Front headlight glass lens
    mats["headlight"] = create_simple_pbr_material(
        "Mat_Headlight_Glass", (0.92, 0.90, 0.82, 1.0), metallic=0.05, roughness=0.08,
        emission_rgba=(1.0, 0.95, 0.80, 1.0), emission_strength=0.6
    )
    # Rear taillight & amber beacon lens
    mats["taillight"] = create_simple_pbr_material(
        "Mat_Taillight_Red", (0.72, 0.04, 0.03, 1.0), metallic=0.05, roughness=0.18,
        emission_rgba=(0.85, 0.06, 0.04, 1.0), emission_strength=0.35
    )
    mats["beacon"] = create_simple_pbr_material(
        "Mat_Beacon_Amber", (0.90, 0.42, 0.02, 1.0), metallic=0.05, roughness=0.15,
        emission_rgba=(1.0, 0.45, 0.02, 1.0), emission_strength=0.5
    )
    return mats


# ---------------------------------------------------------------------------
# BMesh Geometry Helpers
# ---------------------------------------------------------------------------
def ensure_uv_and_normals(bm, uv_scale=0.5):
    uv_layer = bm.loops.layers.uv.verify()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in face.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                u, v = co.x * uv_scale, co.y * uv_scale
            elif ax >= ay and ax >= az:
                u, v = co.y * uv_scale, co.z * uv_scale
            else:
                u, v = co.x * uv_scale, co.z * uv_scale
            loop[uv_layer].uv = (u, v)


def add_box(bm, center, size, mat_idx=0, bevel=0.0, segments=1):
    before_faces = set(bm.faces)
    ret = bmesh.ops.create_cube(bm, size=1.0)
    verts = ret["verts"]
    sx, sy, sz = size
    cx, cy, cz = center
    for v in verts:
        v.co.x = v.co.x * sx + cx
        v.co.y = v.co.y * sy + cy
        v.co.z = v.co.z * sz + cz

    if bevel > 0.0:
        edges = list({e for v in verts for e in v.link_edges})
        bmesh.ops.bevel(
            bm, geom=edges, offset=bevel, offset_type='OFFSET',
            segments=segments, profile=0.5, affect='EDGES'
        )

    for f in bm.faces:
        if f not in before_faces:
            f.material_index = mat_idx
    return verts


def add_cylinder(bm, p0, p1, radius, segments=16, mat_idx=0, cap_ends=True):
    v0 = Vector(p0)
    v1 = Vector(p1)
    axis = v1 - v0
    length = axis.length
    if length < 1e-6:
        return []
    mid = (v0 + v1) * 0.5
    rot = axis.normalized().to_track_quat('Z', 'Y').to_matrix().to_4x4()
    xform = Matrix.Translation(mid) @ rot
    ret = bmesh.ops.create_cone(
        bm, cap_ends=cap_ends, cap_tris=False, segments=segments,
        radius1=radius, radius2=radius, depth=length, matrix=xform
    )
    verts = ret["verts"]
    for v in verts:
        for f in v.link_faces:
            f.material_index = mat_idx
    return verts


def finalize_bmesh_object(name, bm, materials, smooth=False, auto_smooth_deg=35.0):
    ensure_uv_and_normals(bm)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    for m in materials:
        mesh.materials.append(m)

    if smooth:
        for poly in mesh.polygons:
            poly.use_smooth = True

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# Build Frame_Front (origin at (0, 0, 0) = center articulation joint)
# ---------------------------------------------------------------------------
def build_frame_front(mats):
    bm = bmesh.new()
    mat_list = [mats["yellow"], mats["dark"], mats["headlight"], mats["beacon"]]
    YEL, DRK, HLT, BCN = 0, 1, 2, 3

    # 1. Heavy front chassis frame rails (Z=0.44 underbody clearance)
    for sx in (-1, 1):
        add_box(bm, (sx * 0.42, 1.85, 0.68), (0.18, 3.55, 0.48), mat_idx=DRK, bevel=0.015)
    # Crossmembers & belly skid plate at Z=0.44..0.52
    add_box(bm, (0.0, 0.85, 0.48), (0.86, 1.40, 0.08), mat_idx=DRK, bevel=0.01)
    add_box(bm, (0.0, 2.55, 0.50), (0.90, 1.30, 0.12), mat_idx=DRK, bevel=0.01)

    # 2. Front axle housing & differential pumpkin (Y=1.525, Z=0.80)
    add_cylinder(bm, (-0.88, AXLE_HALF_Y, WHEEL_RADIUS), (0.88, AXLE_HALF_Y, WHEEL_RADIUS),
                 radius=0.14, segments=16, mat_idx=DRK)
    add_cylinder(bm, (-0.18, AXLE_HALF_Y, WHEEL_RADIUS), (0.18, AXLE_HALF_Y, WHEEL_RADIUS),
                 radius=0.22, segments=16, mat_idx=DRK)

    # 3. Center articulation joint - Front clevis plates & steering cylinders
    add_box(bm, (0.0, 0.12, 0.58), (0.56, 0.34, 0.08), mat_idx=DRK, bevel=0.01)
    add_box(bm, (0.0, 0.12, 0.96), (0.56, 0.34, 0.08), mat_idx=DRK, bevel=0.01)
    add_cylinder(bm, (0.0, 0.0, 0.50), (0.0, 0.0, 1.04), radius=0.085, segments=16, mat_idx=DRK)
    for sx in (-1, 1):
        add_cylinder(bm, (sx * 0.44, -0.05, 0.76), (sx * 0.48, 0.55, 0.76),
                     radius=0.055, segments=12, mat_idx=DRK)

    # 4. Heavy front bumper / counterweight block (Y=3.42..3.70 -> overall front max Y=3.70)
    add_box(bm, (0.0, 3.55, 0.74), (1.58, 0.30, 0.52), mat_idx=DRK, bevel=0.03)
    # Tow shackles & bumper step ribs
    for sx in (-1, 1):
        add_box(bm, (sx * 0.42, 3.68, 0.62), (0.08, 0.06, 0.16), mat_idx=DRK, bevel=0.008)
    add_box(bm, (0.0, 3.56, 1.01), (1.40, 0.24, 0.04), mat_idx=YEL, bevel=0.01)

    # 5. Long beveled K-700 ochre/yellow engine hood (Y=0.22..3.45, Z=0.92..2.06)
    # Main engine hood body
    add_box(bm, (0.0, 1.84, 1.48), (1.26, 3.22, 1.12), mat_idx=YEL, bevel=0.07, segments=2)
    # Upper hood crown / centerline ridge
    add_box(bm, (0.0, 1.82, 2.05), (0.78, 3.10, 0.10), mat_idx=YEL, bevel=0.03)
    # Engine side recessed louver bays (dark backing + angled louver slats)
    for sx in (-1, 1):
        add_box(bm, (sx * 0.625, 2.05, 1.52), (0.03, 1.75, 0.54), mat_idx=DRK)
        for i in range(11):
            ly = 1.28 + i * 0.15
            add_box(bm, (sx * 0.642, ly, 1.52), (0.02, 0.055, 0.48), mat_idx=YEL, bevel=0.004)
        # Rear hood air intake grille
        add_box(bm, (sx * 0.625, 0.72, 1.62), (0.03, 0.52, 0.36), mat_idx=DRK)

    # 6. Recessed dark radiator grille at front nose (Y=3.44)
    add_box(bm, (0.0, 3.44, 1.50), (1.02, 0.06, 0.84), mat_idx=DRK, bevel=0.01)
    # Horizontal & vertical grille slats
    for iz in range(7):
        gz = 1.15 + iz * 0.115
        add_box(bm, (0.0, 3.465, gz), (0.94, 0.03, 0.025), mat_idx=DRK)
    for ix in range(-2, 3):
        add_box(bm, (ix * 0.18, 3.465, 1.50), (0.025, 0.03, 0.78), mat_idx=DRK)
    # Kirovets front grille bar
    add_box(bm, (0.0, 3.475, 1.84), (0.86, 0.025, 0.07), mat_idx=YEL, bevel=0.005)

    # 7. Twin round front headlights in recessed housings + turn indicators
    for sx in (-1, 1):
        hx = sx * 0.50
        # Outer dark housing
        add_cylinder(bm, (hx, 3.38, 1.24), (hx, 3.48, 1.24), radius=0.115, segments=18, mat_idx=DRK)
        # Glowing lens
        add_cylinder(bm, (hx, 3.46, 1.24), (hx, 3.49, 1.24), radius=0.092, segments=18, mat_idx=HLT)
        # Front amber turn/marker pod on fender wing
        add_box(bm, (sx * 0.76, 2.35, 1.62), (0.10, 0.14, 0.08), mat_idx=BCN, bevel=0.01)

    # 8. Front wheel fender flares / mudguards (covering rear half of front tires)
    for sx in (-1, 1):
        add_box(bm, (sx * 0.94, 1.18, 1.72), (0.58, 0.98, 0.07), mat_idx=YEL, bevel=0.02)
        add_box(bm, (sx * 0.94, 0.72, 1.48), (0.58, 0.08, 0.50), mat_idx=DRK, bevel=0.01)

    # 9. Vertical exhaust stack on right side of hood (X=+0.52, Y=1.35, Z=1.55..3.05)
    ex_x, ex_y = 0.52, 1.35
    add_cylinder(bm, (ex_x, ex_y, 1.55), (ex_x, ex_y, 3.05), radius=0.068, segments=16, mat_idx=DRK)
    # Perforated-style heat shield sleeve
    add_cylinder(bm, (ex_x, ex_y, 1.80), (ex_x, ex_y, 2.68), radius=0.095, segments=16, mat_idx=DRK)
    # Upper flared exhaust tip
    add_cylinder(bm, (ex_x, ex_y, 2.96), (ex_x, ex_y, 3.06), radius=0.076, segments=16, mat_idx=DRK)
    # Intake pre-cleaner mushroom on left side of hood
    add_cylinder(bm, (-0.48, 1.10, 1.98), (-0.48, 1.10, 2.42), radius=0.065, segments=14, mat_idx=DRK)
    add_cylinder(bm, (-0.48, 1.10, 2.42), (-0.48, 1.10, 2.54), radius=0.12, segments=16, mat_idx=DRK)

    obj = finalize_bmesh_object("Frame_Front", bm, mat_list, smooth=False)
    obj.location = (0.0, 0.0, 0.0)

    # 10. SOCKET_Exhaust at top opening of exhaust stack, oriented along plume (+Y in glTF = Up)
    sock = bpy.data.objects.new("SOCKET_Exhaust", None)
    sock.empty_display_type = 'ARROWS'
    sock.empty_display_size = 0.25
    # In Blender with export_yup=True, local +Z_gltf maps from local +Z_blender?
    # Wait: export_yup=True maps node's glTF local +Z from Blender's -Y when rotation=0.
    # Rotating +90 deg around X in Blender aligns Blender's local +Z to Blender +Z? Let's test:
    # Actually: R_x(-90 deg) sends (0,0,1) -> (0,+1,0) in Blender, which export_yup maps to (0,0,-1) in glTF.
    # Wait: R_x(+90 deg) in glTF maps (0,0,1)_gltf -> (0,-1,0)_gltf.
    # R_x(-90 deg) in glTF maps (0,0,1)_gltf -> (0,+1,0)_gltf (UP!).
    # Since export_yup conjugates R_blender by Q_yup (which has X->X), R_x(-90 deg) in Blender
    # becomes R_x(-90 deg) in glTF, so glTF local +Z = (0, +1, 0) UP!
    sock.location = (ex_x, ex_y, 3.07)
    sock.rotation_mode = 'XYZ'
    sock.rotation_euler = Euler((-math.pi * 0.5, 0.0, 0.0), 'XYZ')
    sock.parent = obj
    bpy.context.scene.collection.objects.link(sock)

    return obj


# ---------------------------------------------------------------------------
# Build Frame_Rear (origin at (0, 0, 0) = center articulation joint)
# ---------------------------------------------------------------------------
def build_frame_rear(mats):
    bm = bmesh.new()
    mat_list = [mats["yellow"], mats["dark"], mats["glass"], mats["taillight"], mats["beacon"]]
    YEL, DRK, GLS, TLT, BCN = 0, 1, 2, 3, 4

    # 1. Rear chassis frame rails (Z=0.44 underbody clearance)
    for sx in (-1, 1):
        add_box(bm, (sx * 0.42, -1.70, 0.68), (0.18, 3.10, 0.48), mat_idx=DRK, bevel=0.015)
    # Rear crossmembers & belly plate
    add_box(bm, (0.0, -0.90, 0.48), (0.86, 1.30, 0.08), mat_idx=DRK, bevel=0.01)
    add_box(bm, (0.0, -2.55, 0.52), (0.88, 1.25, 0.14), mat_idx=DRK, bevel=0.01)

    # 2. Center articulation joint - Rear clevis
    add_box(bm, (0.0, -0.14, 0.77), (0.50, 0.28, 0.28), mat_idx=DRK, bevel=0.015)

    # 3. Rear axle housing & differential (Y=-1.525, Z=0.80)
    add_cylinder(bm, (-0.88, -AXLE_HALF_Y, WHEEL_RADIUS), (0.88, -AXLE_HALF_Y, WHEEL_RADIUS),
                 radius=0.14, segments=16, mat_idx=DRK)
    add_cylinder(bm, (-0.18, -AXLE_HALF_Y, WHEEL_RADIUS), (0.18, -AXLE_HALF_Y, WHEEL_RADIUS),
                 radius=0.22, segments=16, mat_idx=DRK)

    # 4. Fuel & hydraulic tanks on chassis sides (Y=-0.65..-0.18)
    for sx in (-1, 1):
        add_box(bm, (sx * 0.62, -0.45, 0.86), (0.34, 0.62, 0.46), mat_idx=DRK, bevel=0.03)

    # 5. Tall boxy K-700 Cab (Y=-1.55..-0.15, Z=1.35..3.25, X=±0.88)
    # Cab floor & lower skirt
    add_box(bm, (0.0, -0.85, 1.44), (1.76, 1.40, 0.22), mat_idx=YEL, bevel=0.03)
    # Cab doors & lower panels (Z=1.55..2.22)
    add_box(bm, (0.0, -0.85, 1.88), (1.74, 1.38, 0.68), mat_idx=YEL, bevel=0.03)
    # Cab upper greenhouse pillars (4 corners + rear center)
    for sx in (-1, 1):
        for sy, py in ((1, -0.20), (-1, -1.50)):
            add_box(bm, (sx * 0.82, py, 2.68), (0.11, 0.11, 0.96), mat_idx=YEL, bevel=0.015)
        # Side door middle B-pillar
        add_box(bm, (sx * 0.82, -0.85, 2.68), (0.09, 0.10, 0.96), mat_idx=YEL, bevel=0.01)

    # Dark tinted glass windows (recessed slightly inside pillars)
    # Front windshield
    add_box(bm, (0.0, -0.19, 2.68), (1.52, 0.04, 0.86), mat_idx=GLS)
    # Rear window
    add_box(bm, (0.0, -1.51, 2.68), (1.52, 0.04, 0.86), mat_idx=GLS)
    # Side windows
    for sx in (-1, 1):
        add_box(bm, (sx * 0.84, -0.85, 2.68), (0.04, 1.18, 0.84), mat_idx=GLS)
        # Lower door glass (offset outer face to ±0.882 m so it never Z-fights with the ±0.870 m door panel)
        add_box(bm, (sx * 0.867, -0.52, 1.92), (0.03, 0.44, 0.42), mat_idx=GLS)

    # Cab roof bezel with subtle overhang (Z=3.16..3.26 -> top at 3.26)
    add_box(bm, (0.0, -0.85, 3.20), (1.90, 1.56, 0.12), mat_idx=YEL, bevel=0.03, segments=2)
    add_box(bm, (0.0, -0.85, 3.14), (1.80, 1.46, 0.04), mat_idx=DRK)

    # Roof amber beacon light (top at Z=3.35 -> overall height = 3.35 m)
    add_cylinder(bm, (0.0, -0.45, 3.26), (0.0, -0.45, 3.29), radius=0.075, segments=14, mat_idx=DRK)
    add_cylinder(bm, (0.0, -0.45, 3.29), (0.0, -0.45, 3.35), radius=0.062, segments=14, mat_idx=BCN)
    # Roof front marker / work lights
    for sx in (-1, 1):
        add_box(bm, (sx * 0.62, -0.09, 3.21), (0.14, 0.07, 0.07), mat_idx=BCN, bevel=0.008)

    # Side mirrors on tubular arms (X=±1.24 -> overall width ~2.53 m)
    for sx in (-1, 1):
        add_cylinder(bm, (sx * 0.86, -0.22, 2.86), (sx * 1.21, -0.18, 2.86), radius=0.018, segments=8, mat_idx=DRK)
        add_cylinder(bm, (sx * 0.86, -0.22, 2.46), (sx * 1.21, -0.18, 2.52), radius=0.018, segments=8, mat_idx=DRK)
        add_box(bm, (sx * 1.23, -0.17, 2.69), (0.07, 0.14, 0.34), mat_idx=DRK, bevel=0.015)

    # Cab entry steps / ladders on both sides
    for sx in (-1, 1):
        for sy in (-0.30, -0.62):
            add_cylinder(bm, (sx * 0.94, sy, 0.56), (sx * 0.88, sy, 1.38), radius=0.02, segments=8, mat_idx=DRK)
        for sz in (0.62, 0.92, 1.20):
            add_box(bm, (sx * 0.93, -0.46, sz), (0.14, 0.34, 0.03), mat_idx=DRK)

    # 6. Massive rear fenders over rear tires (Y=-2.45..-0.65, Z=1.60..1.84, X=±0.64..±1.25)
    for sx in (-1, 1):
        # Top flat fender deck
        add_box(bm, (sx * 0.95, -1.525, 1.78), (0.62, 1.15, 0.07), mat_idx=YEL, bevel=0.02)
        # Front sloped fender skirt
        add_box(bm, (sx * 0.95, -0.78, 1.56), (0.62, 0.42, 0.07), mat_idx=YEL, bevel=0.015)
        # Rear sloped fender skirt + mudflap
        add_box(bm, (sx * 0.95, -2.28, 1.54), (0.62, 0.44, 0.07), mat_idx=YEL, bevel=0.015)
        add_box(bm, (sx * 0.95, -2.46, 1.28), (0.60, 0.04, 0.48), mat_idx=DRK)
        # Inner fender wall
        add_box(bm, (sx * 0.65, -1.525, 1.48), (0.05, 1.20, 0.56), mat_idx=DRK)

        # Rear taillight cluster
        add_box(bm, (sx * 0.92, -2.48, 1.58), (0.24, 0.06, 0.11), mat_idx=DRK, bevel=0.008)
        add_box(bm, (sx * 0.92, -2.51, 1.58), (0.18, 0.02, 0.07), mat_idx=TLT)

    # 7. Rear 3-point hitch / tow mount (Y=-3.53..-3.10 -> overall rear min Y=-3.53)
    add_box(bm, (0.0, -3.22, 0.84), (0.86, 0.24, 0.56), mat_idx=DRK, bevel=0.02)
    for sx in (-1, 1):
        # Twin lower lift arms extending to Y=-3.53
        add_box(bm, (sx * 0.34, -3.38, 0.62), (0.09, 0.30, 0.10), mat_idx=DRK, bevel=0.01)
        # Upper hydraulic lift cylinder
        add_cylinder(bm, (sx * 0.28, -2.85, 1.24), (sx * 0.28, -3.32, 0.98), radius=0.055, segments=12, mat_idx=DRK)
    # Center top link & drawbar clevis
    add_cylinder(bm, (0.0, -3.12, 1.12), (0.0, -3.48, 1.02), radius=0.045, segments=12, mat_idx=DRK)
    add_box(bm, (0.0, -3.44, 0.54), (0.18, 0.18, 0.12), mat_idx=DRK, bevel=0.01)

    obj = finalize_bmesh_object("Frame_Rear", bm, mat_list, smooth=False)
    obj.location = (0.0, 0.0, 0.0)
    return obj


# ---------------------------------------------------------------------------
# Build Wheel (origin at exact axle center (0, 0, 0) in local space)
# ---------------------------------------------------------------------------
def build_wheel(name, is_right, location, mats):
    bm = bmesh.new()
    mat_list = [mats["tire"], mats["yellow"], mats["dark"]]
    TIR, YEL, DRK = 0, 1, 2

    # Wheel axis is X!
    carcass_r = 0.755
    lug_tip_r = WHEEL_RADIUS  # 0.80 m
    half_w = WHEEL_WIDTH * 0.5  # 0.29 m
    side_sign = 1.0 if is_right else -1.0

    # 1. Tire carcass torus-like profile (lathe around X)
    n_circ = 36
    profile = [
        (RIM_RADIUS, -half_w * 0.72),
        (0.56, -half_w * 0.96),
        (0.68, -half_w * 0.99),
        (carcass_r, -half_w * 0.84),
        (carcass_r, half_w * 0.84),
        (0.68, half_w * 0.99),
        (0.56, half_w * 0.96),
        (RIM_RADIUS, half_w * 0.72),
    ]
    rings = []
    for i in range(n_circ):
        ang = 2.0 * math.pi * i / n_circ
        cy, cz = math.cos(ang), math.sin(ang)
        ring = [bm.verts.new((px, r * cy, r * cz)) for (r, px) in profile]
        rings.append(ring)

    for i in range(n_circ):
        r0 = rings[i]
        r1 = rings[(i + 1) % n_circ]
        for j in range(len(profile) - 1):
            f = bm.faces.new((r0[j], r0[j + 1], r1[j + 1], r1[j]))
            f.material_index = TIR

    # 2. Deeply sculpted staggered chevron agricultural tread lugs
    n_lugs = 20
    for i in range(n_lugs):
        for side in (-1, 1):
            # Stagger left & right lugs by half a pitch
            phase = 0.5 if side > 0 else 0.0
            ang_center = 2.0 * math.pi * (i + phase) / n_lugs

            # Lug spans from center (x=0) out to shoulder (x=side * 0.275), angled ~36 deg
            x_inner = side * 0.018
            x_outer = side * (half_w * 0.94)
            ang_sweep = 0.21 * side  # chevron sweep angle

            # Build 8-vertex beveled lug bar
            w_ang = 0.058  # circumferential half-width at base
            w_tip = 0.042  # narrower at outer tip for bevel look

            def lug_pt(x_val, ang_val, rad):
                return bm.verts.new((x_val, rad * math.cos(ang_val), rad * math.sin(ang_val)))

            a_in = ang_center
            a_out = ang_center + ang_sweep
            r_base = carcass_r - 0.012
            r_top = lug_tip_r

            v_b0 = lug_pt(x_inner, a_in - w_ang, r_base)
            v_b1 = lug_pt(x_inner, a_in + w_ang, r_base)
            v_b2 = lug_pt(x_outer, a_out + w_ang, r_base)
            v_b3 = lug_pt(x_outer, a_out - w_ang, r_base)

            v_t0 = lug_pt(x_inner, a_in - w_tip, r_top)
            v_t1 = lug_pt(x_inner, a_in + w_tip, r_top)
            v_t2 = lug_pt(x_outer, a_out + w_tip, r_top)
            v_t3 = lug_pt(x_outer, a_out - w_tip, r_top)

            if side > 0:
                quads = [
                    (v_t0, v_t1, v_t2, v_t3),
                    (v_b0, v_b1, v_t1, v_t0),
                    (v_b1, v_b2, v_t2, v_t1),
                    (v_b2, v_b3, v_t3, v_t2),
                    (v_b3, v_b0, v_t0, v_t3),
                ]
            else:
                quads = [
                    (v_t3, v_t2, v_t1, v_t0),
                    (v_t0, v_t1, v_b1, v_b0),
                    (v_t1, v_t2, v_b2, v_b1),
                    (v_t2, v_t3, v_b3, v_b2),
                    (v_t3, v_t0, v_b0, v_b3),
                ]
            for q in quads:
                f = bm.faces.new(q)
                f.material_index = TIR

    # 3. Heavy-duty recessed steel rim (yellow outer lip/dish + dark hub/lug bolts)
    # Outer yellow rim barrel
    add_cylinder(bm, (-half_w * 0.72, 0, 0), (half_w * 0.72, 0, 0),
                 radius=RIM_RADIUS + 0.01, segments=28, mat_idx=YEL)
    # Recessed yellow rim dish on outer face
    add_cylinder(bm, (side_sign * 0.04, 0, 0), (side_sign * 0.11, 0, 0),
                 radius=RIM_RADIUS * 0.88, segments=24, mat_idx=YEL)
    # Dark central planetary hub
    add_cylinder(bm, (-0.16, 0, 0), (side_sign * 0.22, 0, 0),
                 radius=0.175, segments=18, mat_idx=DRK)
    # Hub cap
    add_cylinder(bm, (side_sign * 0.20, 0, 0), (side_sign * 0.26, 0, 0),
                 radius=0.105, segments=14, mat_idx=DRK)
    # Ring of 10 lug bolts
    for b in range(10):
        bang = 2.0 * math.pi * b / 10.0
        by = 0.135 * math.cos(bang)
        bz = 0.135 * math.sin(bang)
        add_cylinder(bm, (side_sign * 0.18, by, bz), (side_sign * 0.23, by, bz),
                     radius=0.018, segments=8, mat_idx=DRK)

    obj = finalize_bmesh_object(name, bm, mat_list, smooth=True)
    obj.location = location
    return obj


# ---------------------------------------------------------------------------
# Collision Primitives (COL_CONVEX_*)
# ---------------------------------------------------------------------------
def build_convex_box(name, center, size):
    bm = bmesh.new()
    add_box(bm, center, size, mat_idx=0, bevel=0.0)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# Verification & Reporting
# ---------------------------------------------------------------------------
def print_verification_report():
    import struct, json
    with open(GLB_PATH, "rb") as f:
        f.read(12)
        chunk_len = struct.unpack("<I", f.read(4))[0]
        f.read(4)
        gltf = json.loads(f.read(chunk_len))

    print("\n" + "=" * 68)
    print("KIROVETS K-700 EXPORT & VERIFICATION REPORT")
    print("=" * 68)
    print(f"Blend saved : {BLEND_PATH} ({os.path.getsize(BLEND_PATH):,} bytes)")
    print(f"GLB exported: {GLB_PATH} ({os.path.getsize(GLB_PATH):,} bytes)")
    print(f"Embedded images: {len(gltf.get('images', []))}, textures: {len(gltf.get('textures', []))}, materials: {len(gltf.get('materials', []))}")

    node_names = [n.get("name") for n in gltf.get("nodes", [])]
    print(f"Exported nodes ({len(node_names)}): {node_names}")

    # Check total verts/tris & bounds from Blender objects
    total_verts = 0
    total_tris = 0
    g_min = Vector((1e9, 1e9, 1e9))
    g_max = Vector((-1e9, -1e9, -1e9))

    for obj in bpy.data.objects:
        if obj.type != 'MESH':
            continue
        mesh = obj.data
        total_verts += len(mesh.vertices)
        total_tris += sum(max(1, len(p.vertices) - 2) for p in mesh.polygons)
        if not obj.name.startswith("COL_"):
            for corner in obj.bound_box:
                wc = obj.matrix_world @ Vector(corner)
                # Convert Blender (X, Y, Z) -> glTF (X, Z, -Y)
                gc = Vector((wc.x, wc.z, -wc.y))
                g_min.x = min(g_min.x, gc.x)
                g_min.y = min(g_min.y, gc.y)
                g_min.z = min(g_min.z, gc.z)
                g_max.x = max(g_max.x, gc.x)
                g_max.y = max(g_max.y, gc.y)
                g_max.z = max(g_max.z, gc.z)

    print(f"Total vertices: {total_verts:,}, triangles: {total_tris:,}")
    print(f"Overall glTF AABB min: [{g_min.x:.4f}, {g_min.y:.4f}, {g_min.z:.4f}]")
    print(f"Overall glTF AABB max: [{g_max.x:.4f}, {g_max.y:.4f}, {g_max.z:.4f}]")
    print(f"Dimensions (W x H x L): {g_max.x - g_min.x:.3f}m x {g_max.y - g_min.y:.3f}m x {g_max.z - g_min.z:.3f}m")

    for wname in ("Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR"):
        wobj = bpy.data.objects[wname]
        p = wobj.location
        print(f"  {wname}: glTF center=({p.x:+.3f}, {p.z:+.3f}, {-p.y:+.3f}), radius={WHEEL_RADIUS:.3f}m, width={WHEEL_WIDTH:.3f}m")

    for cname in ("COL_CONVEX_FrontFrame", "COL_CONVEX_RearFrame", "COL_CONVEX_Cab"):
        cobj = bpy.data.objects[cname]
        cmin = Vector((1e9, 1e9, 1e9))
        cmax = Vector((-1e9, -1e9, -1e9))
        for corner in cobj.bound_box:
            wc = cobj.matrix_world @ Vector(corner)
            gc = Vector((wc.x, wc.z, -wc.y))
            cmin = Vector((min(cmin.x, gc.x), min(cmin.y, gc.y), min(cmin.z, gc.z)))
            cmax = Vector((max(cmax.x, gc.x), max(cmax.y, gc.y), max(cmax.z, gc.z)))
        print(f"  {cname}: glTF min=[{cmin.x:.3f}, {cmin.y:.3f}, {cmin.z:.3f}], max=[{cmax.x:.3f}, {cmax.y:.3f}, {cmax.z:.3f}]")

    sock = bpy.data.objects["SOCKET_Exhaust"]
    sp = sock.matrix_world.translation
    print(f"  SOCKET_Exhaust glTF pos: ({sp.x:+.4f}, {sp.z:+.4f}, {-sp.y:+.4f})")
    print("=" * 68)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    clear_scene()

    mats = build_materials()

    build_frame_front(mats)
    build_frame_rear(mats)

    build_wheel("Wheel_FL", False, (-TRACK_HALF_X,  AXLE_HALF_Y, WHEEL_RADIUS), mats)
    build_wheel("Wheel_FR", True,  ( TRACK_HALF_X,  AXLE_HALF_Y, WHEEL_RADIUS), mats)
    build_wheel("Wheel_RL", False, (-TRACK_HALF_X, -AXLE_HALF_Y, WHEEL_RADIUS), mats)
    build_wheel("Wheel_RR", True,  ( TRACK_HALF_X, -AXLE_HALF_Y, WHEEL_RADIUS), mats)

    # Watertight low-poly convex colliders
    build_convex_box("COL_CONVEX_FrontFrame", (0.0, 1.85, 1.25), (1.58, 3.70, 1.62))
    build_convex_box("COL_CONVEX_RearFrame",  (0.0, -1.78, 1.12), (2.48, 3.50, 1.36))
    build_convex_box("COL_CONVEX_Cab",        (0.0, -0.85, 2.35), (1.88, 1.54, 1.90))

    # Save .blend with packed textures
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)

    # Export .glb (glTF 2.0, Y-up, embedded textures)
    bpy.ops.export_scene.gltf(
        filepath=GLB_PATH,
        export_format='GLB',
        export_yup=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_tangents=True,
        export_materials='EXPORT',
        export_image_format='AUTO',
    )

    print_verification_report()


if __name__ == "__main__":
    main()
