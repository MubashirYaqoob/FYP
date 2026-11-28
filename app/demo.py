"""GEN3D demo: photo -> our generator (GEN3D-Gen) -> textured 3D mesh -> simplifier slider.

Run (from the project folder, venv active):
    python app/demo.py
then open http://127.0.0.1:7860 in the browser.

Stage 1 uses our trained models (configs/default.yaml -> demo.models); pick one in the UI.
Stage 2 (low-poly) is hidden in FYP-1 (demo.show_simplify: false). Simplification - our own QEM and
D-QEM - is FYP-2 work; until then the panel only has a PyMeshLab baseline.
"""
import sys
import time
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gen3d.generator.extract import (clean_mesh, default_camera, extract_mesh, photo_colours, photo_to_tensor,
                                     prepare_photo)  # noqa: E402
from gen3d.generator.model import Generator  # noqa: E402
from gen3d.utils.common import load_config, project_path  # noqa: E402
from scripts.visualize_pipeline import pipeline_figure  # noqa: E402

CFG = load_config()
D = CFG["demo"]
OUT = project_path(D["out_dir"])
OUT.mkdir(parents=True, exist_ok=True)
SHOW_SIMPLIFY = bool(D.get("show_simplify", False))  # FYP-1: off (simplification is FYP-2)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ model
_MODELS = {}


def get_model(name):
    """Load a checkpoint once and keep it in memory: (model, its config)."""
    if name not in _MODELS:
        ck = torch.load(project_path(D["models"][name]), map_location=DEVICE, weights_only=False)
        model = Generator(ck["config"]).to(DEVICE).eval()
        model.load_state_dict(ck["model"])
        _MODELS[name] = (model, ck["config"])
    return _MODELS[name]


MODEL_NAMES = list(D["models"])
get_model(MODEL_NAMES[0])  # load the default model at start-up
IMG_SIZE = _MODELS[MODEL_NAMES[0]][1]["generator"]["encoder"]["img_size"]


def mesh_stats(mesh, seconds):
    return f"**{len(mesh.faces):,}** triangles · **{len(mesh.vertices):,}** vertices · {seconds:.1f} s"


def export_all(mesh, stem):
    """Save the mesh as .glb (viewer, Blender, Unity), .obj and .ply (MeshLab, Blender).
    All three keep the per-vertex colours. Returns [glb, obj, ply] paths."""
    paths = [OUT / f"{stem}.{ext}" for ext in ("glb", "obj", "ply")]
    for p in paths:
        mesh.export(p)
    return [str(p) for p in paths]


# ------------------------------------------------------------------ stage 1: photo -> mesh
def generate(photo_path, model_name, resolution, level, cleanup, use_photo):
    if not photo_path:
        raise gr.Error("Upload a photo first (white or transparent background works best).")
    t0 = time.time()
    try:
        rgba = prepare_photo(photo_path, IMG_SIZE)
    except ValueError:
        raise gr.Error("No object found: the whole photo looks like background.")
    model, mcfg = get_model(model_name)
    t, K = default_camera(mcfg, DEVICE)
    mesh = extract_mesh(model, photo_to_tensor(rgba), t, K, res=int(resolution), level=float(level))
    if mesh is None:
        raise gr.Error("The model found no object in this photo. Try a lower surface threshold.")
    if cleanup:
        mesh = clean_mesh(mesh, D["min_part"], D["smooth_iters"])
    if use_photo:   # real photo colours on the visible side, texture field on the hidden side
        hr = D["photo_res"]
        k_hr = K.cpu().numpy() * (hr / IMG_SIZE)
        k_hr[2, 2] = 1.0
        mesh = photo_colours(mesh, prepare_photo(photo_path, hr), t.cpu().numpy(), k_hr)
    files = export_all(mesh, f"generated_{time.strftime('%H%M%S')}")
    path = files[0]
    seen = Image.fromarray(rgba).convert("RGBA")
    white = Image.new("RGBA", seen.size, (255, 255, 255, 255))
    seen = Image.alpha_composite(white, seen).convert("RGB")
    return seen, path, mesh_stats(mesh, time.time() - t0), path, files


# ------------------------------------------------------------------ stage 2: simplify
def simplify(mesh_path, keep_percent):
    if not mesh_path:
        raise gr.Error("Generate a 3D mesh first (step 1).")
    import pymeshlab

    t0 = time.time()
    src = trimesh.load(mesh_path, force="mesh", process=False)
    target = max(4, int(len(src.faces) * float(keep_percent) / 100))
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=src.vertices.astype(np.float64),
                               face_matrix=src.faces.astype(np.int32)))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=target, preservenormal=True,
                                                optimalplacement=True, planarquadric=True)
    m = ms.current_mesh()
    verts, faces = m.vertex_matrix(), m.face_matrix()
    # colour of each new vertex = colour of the nearest original vertex
    _, idx = cKDTree(src.vertices).query(verts)
    colours = np.asarray(src.visual.vertex_colors)[idx]
    low = trimesh.Trimesh(verts, faces, vertex_colors=colours, process=False)
    files = export_all(low, f"lowpoly_{int(keep_percent)}pct_{time.strftime('%H%M%S')}")
    ratio = len(src.faces) / max(1, len(low.faces))
    return files[0], mesh_stats(low, time.time() - t0) + f" · **{ratio:.0f}×** fewer triangles", files


# ------------------------------------------------------------------ inside the model
def inside(photo_path, model_name):
    if not photo_path:
        raise gr.Error("Upload a photo first.")
    import matplotlib.pyplot as plt

    model, mcfg = get_model(model_name)
    fig = pipeline_figure(model, mcfg, photo_path, res=64)
    path = OUT / f"inside_{time.strftime('%H%M%S')}.png"
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return str(path)


# ------------------------------------------------------------------ UI
# Look: same identity as the poster (dark navy header, teal accent, Space Grotesk + Inter).
THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_md,
    font=[gr.themes.GoogleFont("Inter"), "Segoe UI", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "Consolas", "monospace"],
).set(
    body_background_fill="#f4f6f7",
    block_background_fill="#ffffff",
    block_border_width="1px",
    block_border_color="#e1e6e9",
    block_shadow="0 1px 2px rgba(21,33,47,.05)",
    block_label_text_weight="600",
    button_primary_background_fill="#0e7c70",
    button_primary_background_fill_hover="#0b6a60",
    button_primary_text_color="#ffffff",
    button_large_text_size="17px",
    slider_color="#0e7c70",
)

CSS = """
.gradio-container {max-width: 1320px !important; margin: 0 auto !important;}
#hero {background: #15212f; border-radius: 14px; padding: 26px 32px 22px; color: #eef2f6; margin-bottom: 6px;}
#hero h1 {font-family: 'Space Grotesk', 'Segoe UI', sans-serif; font-size: 46px; line-height: 1; margin: 0;
          letter-spacing: -.02em; color: #fff;}
#hero .sub {font-size: 17px; color: #cfe9e4; margin-top: 8px;}
#hero .chips {display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px;}
#hero .chip {font-size: 13px; padding: 4px 11px; border-radius: 999px; background: rgba(255,255,255,.08);
             border: 1px solid rgba(255,255,255,.16); color: #dfe7ee;}
#hero .chip b {color: #6fd6c7; font-weight: 600;}
.card-title {font-family: 'Space Grotesk', 'Segoe UI', sans-serif; font-size: 18px; font-weight: 600;
             color: #15212f; margin: 2px 0 2px;}
.card-title span {display: inline-grid; place-items: center; width: 24px; height: 24px; border-radius: 50%;
                  background: #0e7c70; color: #fff; font-size: 13px; margin-right: 8px;}
.hint {font-size: 13px; color: #5a6573;}
#go {height: 52px;}
#stats {background: #e3f1ee; border-radius: 10px; padding: 8px 14px; min-height: 42px;}
#stats p {margin: 0; color: #15212f;}
#viewer {border-radius: 12px;}
#foot {text-align: center; font-size: 13px; color: #7a8591; margin-top: 8px;}
"""

examples = sorted(str(p) for p in project_path(D["examples_dir"]).iterdir()
                  if p.suffix.lower() in (".png", ".jpg", ".jpeg"))

HERO = f"""
<div id="hero">
  <h1>GEN3D</h1>
  <div class="sub">One photo in, a coloured 3D model out. Generated by our own trained model.</div>
  <div class="chips">
    <span class="chip"><b>Encoder</b> DINOv2 ViT-S/14</span>
    <span class="chip"><b>Decoder</b> occupancy + colour MLPs</span>
    <span class="chip"><b>Mesh</b> marching cubes</span>
    <span class="chip"><b>Running on</b> {DEVICE.type.upper()}</span>
  </div>
</div>
"""

with gr.Blocks(title="GEN3D Demo", css=CSS, theme=THEME) as demo:
    gr.HTML(HERO)
    mesh_state = gr.State(None)

    with gr.Tabs():
        with gr.Tab("Photo → 3D"):
            with gr.Row(equal_height=False):
                # ---------------- left: input + settings
                with gr.Column(scale=4, min_width=340):
                    gr.HTML('<div class="card-title"><span>1</span>Upload a photo</div>'
                            '<div class="hint">White or transparent background works best.</div>')
                    photo = gr.Image(type="filepath", show_label=False, image_mode=None, format="png",
                                     height=280)
                    gr.HTML('<div class="card-title"><span>2</span>Settings</div>')
                    model_pick = gr.Dropdown(MODEL_NAMES, value=MODEL_NAMES[0], label="Model")
                    with gr.Accordion("Advanced", open=False):
                        res = gr.Radio(D["resolutions"], value=D["default_resolution"],
                                       label="Detail (grid size)", info="64 fast · 128 detailed")
                        level = gr.Slider(0.2, 0.8, value=D["default_level"], step=0.05,
                                          label="Surface threshold",
                                          info="lower keeps thin parts but may add blobs; higher is cleaner")
                        cleanup = gr.Checkbox(True, label="Clean up mesh (remove floating bits, light smoothing)")
                        use_photo = gr.Checkbox(True, label="Photo colours on the visible side")
                    go = gr.Button("Generate 3D", variant="primary", size="lg", elem_id="go")
                    gr.Examples(examples, inputs=photo, label="No photo? Try an example",
                                examples_per_page=10)

                # ---------------- right: result
                with gr.Column(scale=7, min_width=420):
                    gr.HTML('<div class="card-title"><span>3</span>Your 3D model</div>'
                            '<div class="hint">Drag to rotate, scroll to zoom. Takes about 20–30 s on a CPU.</div>')
                    view1 = gr.Model3D(show_label=False, height=500, elem_id="viewer",
                                       clear_color=(0.96, 0.97, 0.97, 1.0))
                    stats1 = gr.Markdown("Upload a photo and press **Generate 3D**.", elem_id="stats")
                    with gr.Row():
                        seen = gr.Image(label="What the model sees (224 × 224)", height=190,
                                        interactive=False, scale=1)
                        dl1 = gr.File(label="Download (.glb · .obj · .ply)", file_count="multiple",
                                      interactive=False, scale=1)

        with gr.Tab("Inside the model"):
            gr.HTML('<div class="card-title">What happens to your photo, step by step</div>'
                    '<div class="hint">Uses the photo and model from the first tab: DINOv2 features, 3D points '
                    'projected onto the photo, inside-probability slices, coloured points and the final mesh. '
                    'About 20 s on a CPU.</div>')
            go3 = gr.Button("Show inside the model", variant="primary")
            inside_img = gr.Image(show_label=False, interactive=False)

        with gr.Tab("Make it low-poly", visible=SHOW_SIMPLIFY):
            with gr.Row():
                keep = gr.Slider(1, 100, value=D["default_keep"], step=1,
                                 label="Keep % of triangles", scale=3)
                go2 = gr.Button("Simplify", variant="primary", scale=1)
            with gr.Row():
                with gr.Column():
                    view_orig = gr.Model3D(label="Original", height=380,
                                           clear_color=(0.96, 0.97, 0.97, 1.0))
                with gr.Column():
                    view_low = gr.Model3D(label="Low-poly · QEM baseline (PyMeshLab)", height=380,
                                          clear_color=(0.96, 0.97, 0.97, 1.0))
                    stats2 = gr.Markdown()
                    dl2 = gr.File(label="Download low-poly mesh (.glb · .obj · .ply)",
                                  file_count="multiple", interactive=False)

    gr.HTML('<div id="foot">GEN3D · Final Year Project · Department of Computer Science, FAST-NUCES Peshawar</div>')

    gen_event = go.click(generate, [photo, model_pick, res, level, cleanup, use_photo],
                         [seen, view1, stats1, mesh_state, dl1])
    if SHOW_SIMPLIFY:
        gen_event.then(lambda p: p, mesh_state, view_orig)
        go2.click(simplify, [mesh_state, keep], [view_low, stats2, dl2])
    go3.click(inside, [photo, model_pick], inside_img)

if __name__ == "__main__":
    demo.launch(server_port=D["port"], inbrowser=True)
