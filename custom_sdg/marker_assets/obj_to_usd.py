"""Convert the marker OBJs (make_marker.py output) into USD assets for the SDG.

Run with Isaac Sim's Python (needs `pxr`):  ~/isaac-sim/python.sh obj_to_usd.py <obj_dir> [<usd_dir>]
Each `<name>.obj` becomes `<name>.usda` (metres, Z up): one Mesh with per-face-vertex UVs and a UsdPreviewSurface
material sampling the shared colour atlas (copied next to the USD files). The mesh frame is kept unchanged.
"""
import glob
import os
import shutil
import sys

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})  # makes `pxr` importable in Isaac Sim's Python

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt  # noqa: E402


def read_obj(path):
    v, vt, faces = [], [], []
    for line in open(path):
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            v.append(Gf.Vec3f(*map(float, p[1:4])))
        elif p[0] == "vt":
            vt.append(Gf.Vec2f(float(p[1]), float(p[2])))
        elif p[0] == "f":
            faces.append([tuple(int(x) - 1 for x in q.split("/")[:2]) for q in p[1:]])
    return v, vt, faces


def convert(obj, out_dir, atlas_name):
    name = os.path.splitext(os.path.basename(obj))[0]
    v, vt, faces = read_obj(obj)
    stage = Usd.Stage.CreateNew(os.path.join(out_dir, name + ".usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/" + "Marker")
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/Marker/geom")
    mesh.CreatePointsAttr(Vt.Vec3fArray(v))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([len(f) for f in faces]))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([i for f in faces for i, _ in f]))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray([vt[t] for f in faces for _, t in f]))
    lo = [min(p[i] for p in v) for i in range(3)]
    hi = [max(p[i] for p in v) for i in range(3)]
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*lo), Gf.Vec3f(*hi)]))

    mat = UsdShade.Material.Define(stage, "/Marker/Looks/plastic")
    shader = UsdShade.Shader.Define(stage, "/Marker/Looks/plastic/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    reader = UsdShade.Shader.Define(stage, "/Marker/Looks/plastic/st_reader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, "/Marker/Looks/plastic/atlas")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("./" + atlas_name)
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()
    return name, len(v), len(faces)


def main():
    obj_dir = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else obj_dir
    os.makedirs(out_dir, exist_ok=True)
    atlas = "marker_atlas.png"
    if os.path.abspath(out_dir) != os.path.abspath(obj_dir):
        shutil.copy(os.path.join(obj_dir, atlas), os.path.join(out_dir, atlas))
    for obj in sorted(glob.glob(os.path.join(obj_dir, "*.obj"))):
        print("%s: %d points, %d faces" % convert(obj, out_dir, atlas))


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
