import base64
import csv
import mimetypes
import tempfile
from functools import lru_cache
from pathlib import Path

import dash_mantine_components as dmc
import diskcache
import numpy as np
import plotly.graph_objects as go
import umap
from dash import (Dash, DiskcacheManager, Input, Output, State, callback,
                  dash_table, dcc, html)
from dash.exceptions import PreventUpdate

from planktolab.inference import predict_single, run_inference
from planktolab.models.backbone import get_available_models
from planktolab.pipeline import (run_detect_suspect, run_resize_images,
                                 run_train, run_train_kfolds)
from planktolab.utils import generate_default_path_name


# ============================================================================
# Helpers
# ============================================================================
def _alert(message, color="green"):
    return dmc.Alert(message, color=color, withCloseButton=True, mt="md")


def _clean(value):
    """'' / '   ' / None -> None, sinon la chaîne sans espaces."""
    if isinstance(value, str):
        value = value.strip()
    return value or None


def _error(exc):
    return _alert(f"{type(exc).__name__}: {exc}", color="red")


def _file_to_data_uri(path):
    mime = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as f:
        return f"data:{mime};base64,{base64.b64encode(f.read()).decode()}"


def _save_upload(contents, filename):
    """Enregistre une image uploadée dans un dossier temporaire et retourne son chemin."""
    _, b64 = contents.split(",", 1)
    folder = Path(tempfile.gettempdir()) / "planktolab_uploads"
    folder.mkdir(exist_ok=True)
    path = folder / Path(filename or "upload.png").name
    path.write_bytes(base64.b64decode(b64))
    return str(path)


# ============================================================================
# Pages
# ============================================================================
def create_model_setting(clean_labels):
    """Formulaire commun à 'Train' et 'Clean Labels' (k-fold)."""
    prefix = "kfold" if clean_labels else "train"

    if clean_labels:
        specific_setting = dmc.NumberInput(
            label="K-Fold (for suspect detection)", min=2, w=250, id="kfold-input", value=5
        )
    else:
        specific_setting = dmc.Group([
            dmc.TextInput(label="Validation folder", placeholder="Optional (else 20% split)", id="val-folder"),
            dmc.TextInput(label="Test folder", placeholder="Optional (else 20% split)", id="test-folder"),
        ])

    return html.Div([
        dmc.Fieldset(
            children=[
                dmc.Group([
                    dmc.TextInput(label="Output folder (will be created)", w=300,
                                  value=generate_default_path_name(), id="output-folder"),
                    dmc.TextInput(label="Train folder", placeholder="Input folder", w=300, id="train-folder"),
                    specific_setting,
                ]),
                dmc.Group([
                    dmc.Select(
                        data=[{"value": m, "label": m} for m in get_available_models()],
                        placeholder="Select a model", id="model-select", label="Model",
                    ),
                    dmc.NumberInput(label="Batch size", min=1, max=2048, id="batch-size-input", value=64),
                    dmc.NumberInput(label="Max epochs", min=1, id="max-epoch", value=20),
                    dmc.NumberInput(label="Image size", min=8, id="image-size", value=128),
                    dmc.NumberInput(
                        label="learning rate",
                        value=1e-4,
                        #decimalScale=2,
                        min=1e-8,
                        step=0.0005,
                        #max=1,
                        #w=250,
                        mt="md",
                        id="lr"
                    )
                    ], mt="sm"),
                dmc.Button("Run K-Fold" if clean_labels else "Train",
                           id=f"{prefix}-button", color="blue", mt="md"),
            ],
            variant="filled", radius="sm", id=f"{prefix}-settings",
        ),
        html.Div(id=f"{prefix}-alert"),
    ])


prepare_data_setting = html.Div([
    dmc.Fieldset(
        children=[
            dmc.TextInput(label="Input folder", placeholder="Input folder", id="input-folder-prepare"),
            dmc.TextInput(label="Output folder", placeholder="Output folder", id="output-folder-prepare"),
            dmc.NumberInput(label="Image size", min=32, max=1024, w=250, id="image-size-input", value=128),
            dmc.Button("Resize Images", id="resize-button", color="blue", mt="md"),
        ],
        variant="filled", radius="sm", id="prepare-data-setting",
    ),
    html.Div(id="prepare-alert"),
])


detect_suspect_setting = html.Div([
    dmc.Group([
        dmc.TextInput(label="K-fold folder", placeholder="Folder that contains kfold results",
                      w=300, id="input-folder-detect"),
        dmc.TextInput(label="Output folder", placeholder="Default: <kfold folder>/suspects",
                      w=300, id="output-folder-detect"),
        dmc.Select(
            data=[
                {"value": "self_confidence", "label": "Self Confidence"},
                {"value": "normalized_margin", "label": "Normalized Margin"},
                {"value": "knn", "label": "K Nearest Neighbors"},
            ],
            value="self_confidence", id="method-select", label="Method",
        ),
        dmc.NumberInput(label="Threshold", min=0.0, max=1.0, step=0.01, w=150,
                        id="threshold-input", value=0.5),
    ], align="flex-end"),
    dmc.Button("Detect Suspects", id="detect-button", color="blue", mt="md"),
    html.Div(id="detect-alert"),
    html.Div(id="detect-table", style={"marginTop": "10px"}),
])


plot_images = html.Div([
    dmc.Group([
        dmc.TextInput(label="K-fold folder", placeholder="Folder that contains kfold results",
                      w=300, id="input-folder-plot"),
        dmc.Select(data=[], placeholder="Select a fold", id="fold-select-plot",
                   disabled=True, label="Fold"),
        dmc.Button("Plot Images", id="plot-button", color="blue"),
    ], align="flex-end"),
    html.Div(id="plot-alert"),
    html.Div([
        dcc.Loading(dcc.Graph(id="umap-graph", style={"flex": "2"})),
        html.Img(id="image-display", style={"marginLeft": "20px", "maxWidth": "400px",
                                            "height": "auto", "alignSelf": "flex-start"}),
    ], style={"display": "flex"}),
])


detect_visualise_suspect_setting = dmc.Tabs(
    [
        dmc.TabsList([
            dmc.TabsTab("Detect Suspects", value="suspects"),
            dmc.TabsTab("Visualise", value="visualise"),
        ]),
        dmc.TabsPanel(detect_suspect_setting, value="suspects", pt="md"),
        dmc.TabsPanel(plot_images, value="visualise", pt="md"),
    ],
    value="suspects", variant="default", radius="md",
)


inference_setting = html.Div([
    dmc.Fieldset(
        children=[
            dmc.TextInput(label="Model folder", placeholder="Folder that contains the trained model",
                          id="inference-model-folder", w=500),
            dmc.SegmentedControl(
                id="inference-mode", value="folder", mt="md",
                data=[{"value": "folder", "label": "Whole folder"},
                      {"value": "image", "label": "Single image"}],
            ),

            # ---- mode dossier ----
            html.Div([
                dmc.Group([
                    dmc.TextInput(label="Input folder", placeholder="Folder with the images",
                                  id="input-folder-inference-images", w=300),
                    dmc.TextInput(label="Output folder", placeholder="Where to save the results",
                                  id="output-folder-inference", w=300),
                    dmc.Select(
                        label="Output type", id="inference-output-type", value="csv",
                        data=[{"value": "csv", "label": "CSV"},
                              {"value": "folder_simlink", "label": "Folders (symlinks)"},
                              {"value": "folder_copy", "label": "Folders (copies)"}],
                    ),
                ]),
                dmc.Button("Run Inference", id="inference-button", color="blue", mt="md"),
                dcc.Loading(html.Div(id="inference-folder-result")),
            ], id="inference-folder-block", style={"marginTop": "15px"}),

            # ---- mode image unique ----
            html.Div([
                dmc.Group([
                    dmc.TextInput(label="Image path", placeholder="/path/to/image.jpg",
                                  id="inference-image-path", w=400),
                    dmc.NumberInput(label="Top-k", min=1, max=20, value=5, w=100, id="inference-topk"),
                    dmc.Switch(label="CAM", checked=True, id="inference-gradcam"),
                ], align="flex-end"),
                dmc.Group([
                    dmc.Select(
                        label="CAM method", id="inference-cam-method", value="gradcam++", w=190,
                        data=[{"value": "gradcam", "label": "Grad-CAM"},
                              {"value": "gradcam++", "label": "Grad-CAM++"},
                              {"value": "layercam", "label": "LayerCAM"},
                              {"value": "scorecam", "label": "Score-CAM (slower)"}],
                    ),
                    dmc.Select(
                        label="CAM layer", id="inference-cam-depth", value="last", w=220,
                        data=[{"value": "last", "label": "Last stage (stride 32)"},
                              {"value": "intermediate", "label": "Intermediate (stride 16)"}],
                    ),
                    dmc.NumberInput(label="CAM resolution (px)", min=64, max=1024, step=32,
                                    value=128, w=170, id="inference-cam-size"),
                ], mt="sm"),
                dcc.Upload(
                    id="inference-upload", accept="image/*", multiple=False,
                    children=html.Div(["...or drag & drop / ", html.A("select an image")]),
                    style={"width": "400px", "padding": "12px", "marginTop": "10px", "textAlign": "center",
                           "borderWidth": "1px", "borderStyle": "dashed", "borderRadius": "6px"},
                ),
                dmc.Text(id="inference-upload-name", size="sm", c="dimmed"),
                dmc.Button("Analyse image", id="inference-image-button", color="blue", mt="md"),
                dcc.Loading(html.Div(id="inference-image-result")),
            ], id="inference-image-block", style={"display": "none", "marginTop": "15px"}),
        ],
        variant="filled", radius="sm", id="inference-settings",
    ),
])


# ============================================================================
# Layout & app
# ============================================================================
_LINKS = {
    "link-prepare": "/prepare",
    "link-train": "/train",
    "link-cleanlabels": "/clean-labels",
    "link-inference": "/inference",
}

layout = dmc.AppShell(
    [
        dmc.AppShellHeader(
            dmc.Group([
                dmc.Burger(id="burger", size="sm", hiddenFrom="sm", opened=False),
                dmc.Title("PlanktonLab", c="blue"),
            ], h="100%", px="md")
        ),
        dmc.AppShellNavbar(
            id="navbar",
            children=[
                dmc.NavLink(label="Prepare Data", href="/prepare", id="link-prepare"),
                dmc.NavLink(label="Train", href="/train", id="link-train"),
                dmc.NavLink(label="Clean Labels", href="/clean-labels", id="link-cleanlabels"),
                dmc.NavLink(label="Inference", href="/inference", id="link-inference"),
            ],
            p="md",
        ),
        dmc.AppShellMain(
            dmc.Container([
                dcc.Location(id="url"),
                dcc.Store(id="log-file", data=""),
                dmc.Title("Train", id="title"),
                dmc.Text("", id="description", mb="md"),
                html.Div(id="page-content"),

                # Annulation + logs : seulement pour Train / Clean Labels
                html.Div([
                    dmc.Button("Cancel", color="red", mt="md", id="train-cancel"),
                    html.Pre(id="log-output", style={
                        "height": "400px", "overflowY": "scroll", "backgroundColor": "black",
                        "color": "lime", "padding": "10px", "marginTop": "10px",
                    }),
                ], id="train-extras", style={"display": "none"}),
                dcc.Interval(id="log-interval", interval=2000),
            ], fluid=True),
            id="main-content",
        ),
    ],
    header={"height": 60},
    padding="md",
    navbar={"width": 300, "breakpoint": "sm", "collapsed": {"mobile": True}},
    id="appshell",
)


def create_app():
    cache = diskcache.Cache("./cache")
    background_callback_manager = DiskcacheManager(cache)
    app = Dash(
        __name__,
        background_callback_manager=background_callback_manager,
        suppress_callback_exceptions=True,
    )
    app.layout = dmc.MantineProvider(layout)
    return app


# ============================================================================
# Navigation
# ============================================================================
@callback(
    Output("appshell", "navbar"),
    Input("burger", "opened"),
    State("appshell", "navbar"),
)
def navbar_is_open(opened, navbar):
    navbar["collapsed"] = {"mobile": not opened}
    return navbar


@callback(*[Output(i, "active") for i in _LINKS], Input("url", "pathname"))
def highlight_link(pathname):
    if pathname not in _LINKS.values():
        pathname = "/train"
    return [pathname == p for p in _LINKS.values()]


@callback(
    Output("page-content", "children"),
    Output("title", "children"),
    Output("description", "children"),
    Output("train-extras", "style"),
    Input("url", "pathname"),
)  # pas de prevent_initial_call : sinon la page est vide au premier chargement
def display_page(pathname):
    show, hide = {"display": "block"}, {"display": "none"}
    if pathname == "/prepare":
        return (prepare_data_setting, "Prepare Data",
                "Resize your images before training.", hide)
    if pathname == "/clean-labels":
        content = html.Div([create_model_setting(True), dmc.Divider(my="lg"),
                            detect_visualise_suspect_setting])
        return content, "Clean Labels", "Train with K-fold, then detect (and visualise) suspect labels.", show
    if pathname == "/inference":
        return (inference_setting, "Inference",
                "Run a trained model on a whole folder or on a single image.", hide)
    return create_model_setting(False), "Train", "Train your model.", show


# ============================================================================
# Logs
# ============================================================================
@callback(
    Output("log-file", "data"),
    Input("output-folder", "value"),
    prevent_initial_call=True,
    optional=True,
)
def update_log_file(output_folder):
    output_folder = _clean(output_folder)
    return str(Path(output_folder) / "log.txt") if output_folder else ""


# Ce callback est déclenché par l'Interval sur TOUTES les pages : il ne doit donc
# dépendre que de composants statiques (log-file est un dcc.Store du layout).
@callback(
    Output("log-output", "children"),
    Input("log-interval", "n_intervals"),
    State("log-file", "data"),
)
def update_logs(_, log_file):
    if not log_file:
        return ""
    path = Path(log_file)
    if not path.exists():
        return "No logs yet..."
    try:
        return path.read_text()[-5000:]
    except OSError:
        return "No logs yet..."


# ============================================================================
# Prepare Data
# ============================================================================
@callback(
    Output("prepare-alert", "children"),
    Input("resize-button", "n_clicks"),
    State("input-folder-prepare", "value"),
    State("output-folder-prepare", "value"),
    State("image-size-input", "value"),
    prevent_initial_call=True,
    running=[(Output("resize-button", "disabled"), True, False)],
    background=True,
    optional=True,
)
def resize_images(n_clicks, input_folder, output_folder, image_size):
    if not n_clicks:
        raise PreventUpdate
    input_folder, output_folder = _clean(input_folder), _clean(output_folder)
    if not input_folder or not output_folder:
        return _alert("Input and output folders are required.", "red")
    try:
        run_resize_images(input_folder, output_folder, int(image_size))
    except Exception as e:
        return _error(e)
    return _alert(f"Images resized! Check {output_folder}.")


# ============================================================================
# Train / K-fold
# ============================================================================
@callback(
    Output("train-alert", "children"),
    Input("train-button", "n_clicks"),
    State("model-select", "value"),
    State("train-folder", "value"),
    State("val-folder", "value"),
    State("test-folder", "value"),
    State("output-folder", "value"),
    State("max-epoch", "value"),
    State("batch-size-input", "value"),
    State("image-size", "value"),
    State("lr", "value"),
    prevent_initial_call=True,
    running=[
        (Output("train-settings", "disabled"), True, False),
        (Output("train-button", "disabled"), True, False),
    ],
    cancel=Input("train-cancel", "n_clicks"),
    background=True,
    optional=True,
)
def train_model(n_clicks, model_name, train_folder, val_folder, test_folder,
                output_folder, max_epoch, batch_size, image_size, lr):
    if not n_clicks:
        raise PreventUpdate
    train_folder = _clean(train_folder)
    if not train_folder or not model_name:
        return _alert("Train folder and model are required.", "red")
    output_folder = _clean(output_folder)
    try:
        # '' -> None, sinon run_train essaierait de lire un dossier "" au lieu de faire un split
        run_train(train_folder, model_name, output_folder, int(max_epoch), int(batch_size),
                  val_path=_clean(val_folder), test_path=_clean(test_folder), image_size=image_size, lr=lr)
    except Exception as e:
        return _error(e)
    return _alert(f"Training finished! Check {output_folder} for results.")


@callback(
    Output("kfold-alert", "children"),
    Input("kfold-button", "n_clicks"),
    State("model-select", "value"),
    State("train-folder", "value"),
    State("kfold-input", "value"),
    State("output-folder", "value"),
    State("max-epoch", "value"),
    State("batch-size-input", "value"),
    prevent_initial_call=True,
    running=[
        (Output("kfold-settings", "disabled"), True, False),
        (Output("kfold-button", "disabled"), True, False),
    ],
    cancel=Input("train-cancel", "n_clicks"),
    background=True,
    optional=True,
)
def kfold_model(n_clicks, model_name, train_folder, kfold, output_folder, max_epoch, batch_size):
    if not n_clicks:
        raise PreventUpdate
    train_folder = _clean(train_folder)
    if not train_folder or not model_name:
        return _alert("Train folder and model are required.", "red")
    output_folder = _clean(output_folder)
    try:
        run_train_kfolds(train_folder, model_name, int(kfold), output_folder,
                         int(max_epoch), int(batch_size))
    except Exception as e:
        return _error(e)
    return _alert(f"K-fold finished! Results in {output_folder}. You can now detect suspects.")


# ============================================================================
# Clean Labels : détection des suspects
# ============================================================================
@callback(
    Output("detect-alert", "children"),
    Output("detect-table", "children"),
    Input("detect-button", "n_clicks"),
    State("input-folder-detect", "value"),
    State("output-folder-detect", "value"),
    State("method-select", "value"),
    State("threshold-input", "value"),
    prevent_initial_call=True,
    optional=True,
)
def detect_suspects(n_clicks, kfold_folder, output_folder, method, threshold):
    if not n_clicks:
        raise PreventUpdate
    kfold_folder = _clean(kfold_folder)
    if not kfold_folder or not method:
        return _alert("K-fold folder and method are required.", "red"), None
    output_folder = _clean(output_folder) or str(Path(kfold_folder) / "suspects")
    try:
        run_detect_suspect(kfold_folder, output_folder, method, float(threshold))
        csv_path = Path(output_folder) / f"suspect_samples_{method}.txt"
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
    except Exception as e:
        return _error(e), None

    table = dash_table.DataTable(
        data=rows[:1000],
        columns=[{"name": c, "id": c} for c in ("filename", "label", "score")],
        page_size=15,
        style_table={"overflowX": "auto"},
        style_cell={"textAlign": "left", "maxWidth": 500, "overflow": "hidden", "textOverflow": "ellipsis"},
    )
    return _alert(f"{len(rows)} suspect samples saved in {csv_path}"), table


# ============================================================================
# Clean Labels : visualisation UMAP
# ============================================================================
@callback(
    Output("fold-select-plot", "data"),
    Output("fold-select-plot", "disabled"),
    Output("fold-select-plot", "value"),
    Input("input-folder-plot", "value"),
    optional=True,
)
def list_folds(input_folder):
    input_folder = _clean(input_folder)
    if not input_folder or not Path(input_folder).is_dir():
        return [], True, None
    folds = sorted(
        (p.name.split("_", 1)[1] for p in Path(input_folder).iterdir()
         if p.is_dir() and p.name.startswith("fold_")),
        key=lambda s: int(s) if s.isdigit() else 0,
    )
    data = [{"value": f, "label": f"Fold {f}"} for f in folds]
    return data, not folds, (folds[0] if folds else None)


@lru_cache(maxsize=8)
def _umap_projection(input_folder, fold):
    root = Path(input_folder)
    fold_dir = root / f"fold_{fold}"
    features = np.load(fold_dir / "features.npy")
    labels = np.load(fold_dir / "labels.npy")
    val_idx = np.load(fold_dir / "val_idx.npy")
    # fname.npy et classes.npy sont à la racine (et non dans fold_i/), fname contient TOUTES les images
    fnames = np.load(root / "fname.npy", allow_pickle=True)[val_idx]
    classes = np.load(root / "classes.npy", allow_pickle=True)
    xy = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="euclidean", n_components=2).fit_transform(features)
    return xy, labels, fnames, classes


@callback(
    Output("umap-graph", "figure"),
    Output("plot-alert", "children"),
    Input("plot-button", "n_clicks"),
    State("input-folder-plot", "value"),
    State("fold-select-plot", "value"),
    prevent_initial_call=True,
    optional=True,
)
def compute_umap(n_clicks, input_folder, fold):
    if not n_clicks:
        raise PreventUpdate
    input_folder = _clean(input_folder)
    if not input_folder or not fold:
        return go.Figure(), _alert("Choose a k-fold folder and a fold.", "red")
    try:
        xy, labels, fnames, classes = _umap_projection(input_folder, str(fold))
    except Exception as e:
        return go.Figure(), _error(e)

    fig = go.Figure()
    for class_id, class_name in enumerate(classes):
        mask = labels == class_id
        if not np.any(mask):
            continue
        fig.add_trace(go.Scattergl(
            x=xy[mask, 0], y=xy[mask, 1], customdata=fnames[mask],
            mode="markers", name=str(class_name), marker=dict(size=4),
        ))
    fig.update_layout(height=800, margin=dict(l=10, r=10, t=30, b=10))
    return fig, None


@callback(
    Output("image-display", "src"),
    Input("umap-graph", "clickData"),
    prevent_initial_call=True,
    optional=True,
)
def display_image(click_data):
    if not click_data:
        raise PreventUpdate
    img_path = click_data["points"][0]["customdata"]
    try:
        return _file_to_data_uri(img_path)
    except OSError:
        raise PreventUpdate


# ============================================================================
# Inference
# ============================================================================
@callback(
    Output("inference-folder-block", "style"),
    Output("inference-image-block", "style"),
    Input("inference-mode", "value"),
    optional=True,
)
def toggle_inference_mode(mode):
    show, hide = {"display": "block", "marginTop": "15px"}, {"display": "none"}
    return (show, hide) if mode == "folder" else (hide, show)


@callback(
    Output("inference-upload-name", "children"),
    Input("inference-upload", "filename"),
    optional=True,
)
def show_upload_name(filename):
    return f"Uploaded: {filename}" if filename else ""


@callback(
    Output("inference-folder-result", "children"),
    Input("inference-button", "n_clicks"),
    State("inference-model-folder", "value"),
    State("input-folder-inference-images", "value"),
    State("output-folder-inference", "value"),
    State("inference-output-type", "value"),
    prevent_initial_call=True,
    running=[(Output("inference-button", "disabled"), True, False)],
    background=True,
    optional=True,
)
def run_inference_callback(n_clicks, model_folder, input_folder, output_folder, output_type):
    if not n_clicks:
        raise PreventUpdate
    model_folder, input_folder, output_folder = map(_clean, (model_folder, input_folder, output_folder))
    if not (model_folder and input_folder and output_folder):
        return _alert("Model folder, input folder and output folder are required.", "red")
    try:
        labels, classes = run_inference(model_folder, input_folder, output_path=output_folder,
                                        output_type=output_type)
    except Exception as e:
        return _error(e)

    classes = np.asarray(classes)
    u, counts = np.unique(labels, return_counts=True)
    order = np.argsort(counts)[::-1]
    graph = dcc.Graph(figure=go.Figure(
        data=[go.Bar(x=classes[u][order], y=counts[order])],
        layout=go.Layout(title="Inference Results", xaxis_title="Class", yaxis_title="Count"),
    ))
    return [graph, _alert(f"Inference completed on {len(labels)} images! Results in {output_folder}.")]


@callback(
    Output("inference-image-result", "children"),
    Input("inference-image-button", "n_clicks"),
    State("inference-model-folder", "value"),
    State("inference-image-path", "value"),
    State("inference-upload", "contents"),
    State("inference-upload", "filename"),
    State("inference-topk", "value"),
    State("inference-gradcam", "checked"),
    State("inference-cam-method", "value"),
    State("inference-cam-depth", "value"),
    State("inference-cam-size", "value"),
    prevent_initial_call=True,
    optional=True,
)
def run_single_image_inference(n_clicks, model_folder, image_path, contents, filename, top_k, gradcam,
                               cam_method, cam_depth, cam_size):
    if not n_clicks:
        raise PreventUpdate
    model_folder, image_path = _clean(model_folder), _clean(image_path)
    if not model_folder:
        return _alert("Model folder is required.", "red")
    try:
        if image_path is None and contents:
            image_path = _save_upload(contents, filename)
        if image_path is None:
            return _alert("Give an image path or upload an image.", "red")
        res = predict_single(
            model_folder, image_path, top_k=int(top_k or 5), with_cam=bool(gradcam),
            cam_method=cam_method or "gradcam++", cam_depth=cam_depth or "last",
            cam_size=int(cam_size) if cam_size else None,
        )
    except Exception as e:
        return _error(e)

    img_style = {"maxWidth": "400px", "height": "auto", "borderRadius": "4px"}
    panels = [dmc.Stack([dmc.Text("Image", size="sm", c="dimmed"),
                         html.Img(src=res["image_uri"], style=img_style)], gap="xs")]
    if res["overlay_uri"]:
        panels.append(dmc.Stack([dmc.Text(f"CAM: {res['cam_label']} (predicted class)", size="sm", c="dimmed"),
                                 html.Img(src=res["overlay_uri"], style=img_style)], gap="xs"))

    fig = go.Figure(go.Bar(
        x=res["probas"][::-1], y=res["classes"][::-1], orientation="h",
        text=[f"{p:.1%}" for p in res["probas"][::-1]], textposition="auto",
    ))
    fig.update_layout(title=f"Top-{len(res['classes'])} probabilities",
                      xaxis=dict(range=[0, 1], title="Probability"),
                      height=60 * len(res["classes"]) + 120, margin=dict(l=10, r=10, t=40, b=10))

    return dmc.Stack([
        dmc.Text(f"Prediction: {res['classes'][0]} ({res['probas'][0]:.1%})", fw=700, mt="md"),
        dmc.Group(panels, align="flex-start"),
        dcc.Graph(figure=fig),
    ])


def main():
    app = create_app()
    # use_reloader=False : le reloader de debug relance le process et casse les background callbacks
    app.run(debug=True, use_reloader=False)


if __name__ == "__main__":
    main()