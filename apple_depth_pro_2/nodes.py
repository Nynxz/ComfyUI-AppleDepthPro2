"""ComfyUI V3 nodes for Apple Depth Pro 2 (metric depth + standalone focal length / FoV estimation)."""

from __future__ import annotations

import torch

from comfy.ldm.colormap import turbo
from comfy_api.latest import IO

from .loader import (
    DepthPro2FoVModel,
    DepthPro2Model,
    list_geometry_models,
    normalize_depth_for_display,
    resolve_checkpoint_path,
)

CAT = "image/geometry estimation"
DepthPro2ModelType = IO.Custom("DEPTH_PRO_2_MODEL")
DepthPro2FoVModelType = IO.Custom("DEPTH_PRO_2_FOV_MODEL")


class LoadDepthPro2Model(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        files = list_geometry_models()
        fov_options = ["bundled", "none"] + list(files)
        return IO.Schema(
            node_id="AppleDepthPro2_LoadModel",
            display_name="Load Apple Depth Pro 2 Model",
            category=CAT,
            search_aliases=["depth pro 2 loader", "apple depth pro 2", "ml-depth-pro-2", "metric depth loader"],
            description="Load an Apple Depth Pro 2 checkpoint (S, B, L, or H+ — auto-detected from weights) from "
                        "ComfyUI's models/geometry_estimation folder, wrapped in ComfyUI's native ModelPatcher "
                        "for automatic VRAM offloading.",
            inputs=[
                IO.Combo.Input(
                    "model_name",
                    options=files,
                    tooltip="Depth Pro 2 .safetensors or .pt checkpoint in models/geometry_estimation/.",
                ),
                IO.Combo.Input(
                    "dtype",
                    options=["auto", "bf16", "fp16", "fp32"],
                    default="auto",
                    tooltip="auto uses bf16 on GPU (Apple's trained & evaluated precision) and fp32 on CPU. "
                            "Inverse-depth and FoV heads always execute in fp32.",
                ),
                IO.Combo.Input(
                    "fov_model",
                    options=fov_options,
                    default="bundled",
                    advanced=True,
                    tooltip="bundled: use FoV weights bundled inside model_name; none: skip FoV estimator "
                            "(requires manual focal_length_mm for metric depth); or pick a separate FoV checkpoint.",
                ),
            ],
            outputs=[DepthPro2ModelType.Output(display_name="depth_pro_2_model")],
        )

    @classmethod
    def execute(cls, model_name: str, dtype: str = "auto", fov_model: str = "bundled") -> IO.NodeOutput:
        ckpt_path = resolve_checkpoint_path(model_name)
        if fov_model == "none":
            return IO.NodeOutput(DepthPro2Model(ckpt_path, load_fov=False, dtype=dtype))
        if fov_model == "bundled":
            return IO.NodeOutput(DepthPro2Model(ckpt_path, load_fov=True, dtype=dtype))
        fov_path = resolve_checkpoint_path(fov_model)
        return IO.NodeOutput(DepthPro2Model(ckpt_path, fov_checkpoint_path=fov_path, load_fov=True, dtype=dtype))


class DepthPro2Infer(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AppleDepthPro2_Infer",
            display_name="Apple Depth Pro 2",
            category=CAT,
            search_aliases=["depth pro 2", "apple depth", "metric video depth", "monocular depth", "video depth"],
            description="Estimate sharp, temporally consistent metric depth at full input resolution from a single "
                        "image or a video batch using Apple Depth Pro 2. Outputs a visualized depth IMAGE, raw "
                        "metric depth in metres (MASK), focal length (px and 35mm-eq mm), and FoV (degrees).",
            inputs=[
                DepthPro2ModelType.Input("model"),
                IO.Image.Input(
                    "images",
                    tooltip="Single image or video frames (e.g. Load Image, or Load Video -> Get Video Components).",
                ),
                IO.Combo.Input(
                    "mode",
                    options=["video_buffered", "video_unbuffered", "independent_images"],
                    default="video_buffered",
                    tooltip="video_buffered: overlapping clips cross-faded for steadiest video depth (single images run in 1 pass). "
                            "video_unbuffered: causal KV-cache streaming (lower VRAM on high-res videos). "
                            "independent_images: process batch items independently with no cross-frame attention.",
                ),
                IO.Int.Input(
                    "window",
                    default=16,
                    min=1,
                    max=64,
                    step=1,
                    tooltip="Frames attended together (clip length in buffered mode, KV-cache size in unbuffered mode). "
                            "Lower this first if a high-res video runs low on VRAM.",
                ),
                IO.Int.Input(
                    "overlap",
                    default=4,
                    min=0,
                    max=32,
                    step=1,
                    tooltip="Frames shared and cross-faded between consecutive windows (video_buffered mode only).",
                ),
                IO.Combo.Input(
                    "normalize",
                    options=["video", "frame", "metric_range", "none"],
                    default="video",
                    tooltip="video: single scale across all frames (preserves temporal consistency). "
                            "frame: per-frame min/max. metric_range: map [min_depth_m, max_depth_m] to [1, 0]. "
                            "none: raw focal-normalized inverse depth.",
                ),
                IO.Combo.Input(
                    "colormap",
                    options=["grayscale", "turbo"],
                    default="grayscale",
                    tooltip="Visualization colormap for the depth IMAGE output (near = bright / warm).",
                ),
                IO.Boolean.Input(
                    "invert",
                    default=False,
                    tooltip="Flip near and far (False = near is bright / inverse depth; True = far is bright).",
                ),
                IO.Float.Input(
                    "focal_length_mm",
                    default=0.0,
                    min=0.0,
                    max=500.0,
                    step=0.5,
                    advanced=True,
                    tooltip="Known 35mm-equivalent focal length in mm. 0 = estimate automatically with Depth Pro 2's FoV head.",
                ),
                IO.Float.Input(
                    "min_depth_m",
                    default=0.1,
                    min=0.01,
                    max=100.0,
                    step=0.05,
                    advanced=True,
                    tooltip="Near bound in metres for metric_range normalization.",
                ),
                IO.Float.Input(
                    "max_depth_m",
                    default=100.0,
                    min=0.5,
                    max=10000.0,
                    step=1.0,
                    advanced=True,
                    tooltip="Far clamp in metres for metric_depth output (clips sky infinity) and metric_range normalization.",
                ),
                IO.Float.Input(
                    "clip_percentile",
                    default=0.0,
                    min=0.0,
                    max=5.0,
                    step=0.1,
                    advanced=True,
                    tooltip="Optional symmetric outlier percentile clip when normalizing (0 = exact min/max).",
                ),
            ],
            outputs=[
                IO.Image.Output(display_name="depth", tooltip="Visualized depth map (IMAGE, [0, 1])."),
                IO.Mask.Output(
                    display_name="metric_depth",
                    tooltip="Raw metric depth in metres (clamped to max_depth_m), or inverse depth if FoV is disabled.",
                ),
                IO.Float.Output(display_name="focal_length_px", tooltip="Estimated or supplied focal length in pixels."),
                IO.Float.Output(
                    display_name="fov_deg",
                    tooltip="Field of view in degrees over the shorter axis (compatible with Create Camera Info).",
                ),
                IO.Float.Output(
                    display_name="focal_length_mm",
                    tooltip="35mm-equivalent focal length in mm (plugs directly into Apple SHARP Image to Splat).",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        model: DepthPro2Model,
        images: torch.Tensor,
        mode: str = "video_buffered",
        window: int = 16,
        overlap: int = 4,
        normalize: str = "video",
        colormap: str = "grayscale",
        invert: bool = False,
        focal_length_mm: float = 0.0,
        min_depth_m: float = 0.1,
        max_depth_m: float = 100.0,
        clip_percentile: float = 0.0,
    ) -> IO.NodeOutput:
        res = model.infer(
            images=images,
            mode=mode,
            window=window,
            overlap=overlap,
            focal_length_mm=focal_length_mm,
            max_depth_m=max_depth_m,
        )
        inv = res["inverse_depth"]
        metric = res["metric_depth"]

        vis = normalize_depth_for_display(
            inv_depth=inv,
            metric_depth=metric,
            mode=normalize,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            clip_percentile=clip_percentile,
        )
        if invert:
            vis = 1.0 - vis

        if colormap == "turbo":
            depth_img = turbo(vis).float()
        else:
            depth_img = vis.unsqueeze(-1).expand(-1, -1, -1, 3).contiguous().float()

        metric_out = metric if metric is not None else inv
        return IO.NodeOutput(
            depth_img,
            metric_out.float(),
            float(res["focal_length_px"]),
            float(res["fov_deg"]),
            float(res["focal_length_mm"]),
        )


class LoadDepthPro2FoVModel(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AppleDepthPro2_LoadFoVModel",
            display_name="Load Apple Depth Pro 2 FoV Model",
            category=CAT,
            search_aliases=["depth pro 2 focal", "fov loader", "focal length model", "apple focal"],
            description="Load Apple Depth Pro 2's lightweight (~45 MB) focal-length / FoV estimator without loading "
                        "a full depth backbone. Accepts either depthpro2_focal_bf16.safetensors or any bundled "
                        "depthpro2_*_bf16.safetensors (reads only the fov.* tensors from safetensors).",
            inputs=[
                IO.Combo.Input(
                    "model_name",
                    options=list_geometry_models(),
                    tooltip="depthpro2_focal_bf16.safetensors (or any bundled Depth Pro 2 checkpoint) in models/geometry_estimation/.",
                ),
                IO.Combo.Input(
                    "dtype",
                    options=["auto", "bf16", "fp16", "fp32"],
                    default="auto",
                    tooltip="auto uses bf16 on GPU and fp32 on CPU. The FoV head always runs in fp32.",
                ),
            ],
            outputs=[DepthPro2FoVModelType.Output(display_name="fov_model")],
        )

    @classmethod
    def execute(cls, model_name: str, dtype: str = "auto") -> IO.NodeOutput:
        return IO.NodeOutput(DepthPro2FoVModel(resolve_checkpoint_path(model_name), dtype=dtype))


class DepthPro2EstimateFoV(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AppleDepthPro2_EstimateFoV",
            display_name="Apple Depth Pro 2 Estimate FoV",
            category=CAT,
            search_aliases=["estimate focal length", "estimate fov", "camera focal length", "sharp focal length", "depth pro 2 focal"],
            description="Estimate camera focal length and field of view from a single image or video in a few "
                        "milliseconds (~45 MB VRAM). Connect focal_length_mm directly to Apple SHARP Image to Splat "
                        "for accurate metric scale on AI-generated or EXIF-less images, or fov_deg to Create Camera Info.",
            inputs=[
                DepthPro2FoVModelType.Input("fov_model"),
                IO.Image.Input("images", tooltip="Single image or video batch (median FoV taken over up to max_frames)."),
                IO.Int.Input(
                    "max_frames",
                    default=16,
                    min=1,
                    max=64,
                    advanced=True,
                    tooltip="Maximum number of frames sampled from a video batch for the median FoV estimate.",
                ),
            ],
            outputs=[
                IO.Float.Output(
                    display_name="focal_length_mm",
                    tooltip="35mm-equivalent focal length in mm — plug directly into Apple SHARP Image to Splat.",
                ),
                IO.Float.Output(display_name="focal_length_px", tooltip="Focal length in pixels of the input image."),
                IO.Float.Output(
                    display_name="fov_deg",
                    tooltip="Field of view in degrees over the shorter axis (compatible with Create Camera Info / Render Splat).",
                ),
                IO.Float.Output(display_name="hfov_deg", tooltip="Horizontal field of view in degrees."),
                IO.Float.Output(display_name="vfov_deg", tooltip="Vertical field of view in degrees."),
            ],
        )

    @classmethod
    def execute(cls, fov_model: DepthPro2FoVModel, images: torch.Tensor, max_frames: int = 16) -> IO.NodeOutput:
        res = fov_model.estimate(images, max_frames=max_frames)
        return IO.NodeOutput(
            res["focal_length_mm"],
            res["focal_length_px"],
            res["fov_deg"],
            res["hfov_deg"],
            res["vfov_deg"],
        )


NODES = [LoadDepthPro2Model, DepthPro2Infer, LoadDepthPro2FoVModel, DepthPro2EstimateFoV]
