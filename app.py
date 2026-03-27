from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import numpy as np
import streamlit as st

from src.config import OUTPUT_DIR
from src.image_utils import (
    bgr_to_rgb,
    bytes_to_bgr,
    encode_image_to_jpg_bytes,
    generate_confidence_heatmap,
    save_output_image,
)
from src.pipeline import DetectionPipeline, PipelineResult

# ──────────────────────── page config ────────────────────────
st.set_page_config(
    page_title="VisionScope Studio",
    page_icon="CV",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────── theme-aware CSS + animated metrics ─
st.markdown(
    """
    <style>
    /* ─── Light mode base ─── */
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(37, 99, 235, 0.18), transparent 28%),
            radial-gradient(circle at top right, rgba(13, 148, 136, 0.16), transparent 30%),
            linear-gradient(180deg, #f8fbff 0%, #edf4fb 100%);
    }
    .block-container {
        max-width: 1240px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .hero-card {
        background: rgba(255, 255, 255, 0.86);
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 24px;
        padding: 1.6rem;
        box-shadow: 0 18px 40px rgba(15, 23, 42, 0.08);
        backdrop-filter: blur(8px);
        margin-bottom: 1rem;
    }
    .hero-title { margin: 0; color: #0f172a; font-size: 1.75rem; font-weight: 700; }
    .hero-subtitle { margin: 0.65rem 0 0 0; color: #334155; font-size: 1.05rem; }

    /* ── Animated metric cards ── */
    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.72);
        border: 1px solid rgba(15, 23, 42, 0.06);
        border-radius: 16px;
        padding: 1rem 1.1rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
        position: relative;
        overflow: hidden;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
        animation: metricSlideIn 0.6s cubic-bezier(0.22, 1, 0.36, 1) backwards;
    }
    [data-testid="stMetric"]:nth-child(1) { animation-delay: 0.05s; }
    [data-testid="stMetric"]:nth-child(2) { animation-delay: 0.15s; }
    [data-testid="stMetric"]:nth-child(3) { animation-delay: 0.25s; }
    [data-testid="stMetric"]:nth-child(4) { animation-delay: 0.35s; }
    [data-testid="stMetric"]:hover {
        transform: translateY(-3px) scale(1.02);
        box-shadow: 0 8px 28px rgba(37, 99, 235, 0.15);
    }
    [data-testid="stMetric"]::before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: linear-gradient(90deg, #2563eb, #0d9488, #8b5cf6, #2563eb);
        background-size: 200% 100%;
        animation: gradientShift 3s ease infinite;
    }
    @keyframes metricSlideIn {
        from { opacity: 0; transform: translateY(18px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes gradientShift {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    [data-testid="stMetricLabel"] { color: #475569 !important; }
    [data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-variant-numeric: tabular-nums;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 0.55rem 1.1rem;
        font-weight: 500;
        color: #334155;
        transition: background 0.2s ease;
    }
    .stTabs [data-baseweb="tab"]:hover { background: rgba(37, 99, 235, 0.06); }

    /* Tables */
    .stTable, table, th, td { color: #1e293b !important; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f1f5f9 0%, #e2e8f0 100%);
        border-right: 1px solid rgba(15, 23, 42, 0.08);
    }
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] p {
        color: #1e293b !important;
    }

    /* Subheaders */
    h3, h2 { color: #0f172a !important; }
    p, span, label, .stMarkdown { color: #334155; }

    /* Scanner card */
    .scanner-card {
        background: rgba(255, 255, 255, 0.82);
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 20px;
        padding: 1.2rem;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
        margin-bottom: 1rem;
    }
    .scanner-status {
        display: inline-block;
        background: linear-gradient(135deg, #10b981, #059669);
        color: #fff;
        padding: 0.3rem 0.85rem;
        border-radius: 20px;
        font-size: 0.82rem;
        font-weight: 600;
    }

    /* Batch summary card */
    .batch-card {
        background: rgba(255, 255, 255, 0.82);
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 20px;
        padding: 1.4rem;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
        margin-bottom: 0.8rem;
    }
    .batch-progress-label {
        font-size: 0.88rem;
        color: #475569;
        font-weight: 500;
    }

    /* ─── Dark mode ─── */
    @media (prefers-color-scheme: dark) {
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(37, 99, 235, 0.12), transparent 30%),
                radial-gradient(circle at top right, rgba(13, 148, 136, 0.10), transparent 32%),
                linear-gradient(180deg, #0f172a 0%, #1e293b 100%) !important;
        }
        .hero-card {
            background: rgba(30, 41, 59, 0.85) !important;
            border-color: rgba(148, 163, 184, 0.12) !important;
            box-shadow: 0 18px 40px rgba(0, 0, 0, 0.30) !important;
        }
        .hero-title { color: #f1f5f9 !important; }
        .hero-subtitle { color: #94a3b8 !important; }

        [data-testid="stMetric"] {
            background: rgba(30, 41, 59, 0.70) !important;
            border-color: rgba(148, 163, 184, 0.10) !important;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25) !important;
        }
        [data-testid="stMetric"]:hover {
            box-shadow: 0 8px 28px rgba(99, 102, 241, 0.25) !important;
        }
        [data-testid="stMetricLabel"] { color: #94a3b8 !important; }
        [data-testid="stMetricValue"] { color: #f1f5f9 !important; }

        .stTabs [data-baseweb="tab"] { color: #cbd5e1 !important; }
        .stTabs [data-baseweb="tab"][aria-selected="true"] { color: #f1f5f9 !important; }
        .stTabs [data-baseweb="tab"]:hover { background: rgba(99, 102, 241, 0.10) !important; }

        .stTable, table, th, td { color: #e2e8f0 !important; }
        table { background: rgba(30, 41, 59, 0.60) !important; }
        th { background: rgba(51, 65, 85, 0.50) !important; }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%) !important;
            border-right-color: rgba(148, 163, 184, 0.10) !important;
        }
        section[data-testid="stSidebar"] .stMarkdown,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] p {
            color: #cbd5e1 !important;
        }

        h3, h2 { color: #f1f5f9 !important; }
        p, span, label, .stMarkdown { color: #94a3b8 !important; }
        .stSubheader, [data-testid="stSubheader"] { color: #f1f5f9 !important; }

        .stButton > button {
            background: rgba(51, 65, 85, 0.60) !important;
            color: #f1f5f9 !important;
            border-color: rgba(148, 163, 184, 0.15) !important;
        }
        .stButton > button:hover { background: rgba(71, 85, 105, 0.70) !important; }
        .stDownloadButton > button {
            background: rgba(51, 65, 85, 0.60) !important;
            color: #f1f5f9 !important;
            border-color: rgba(148, 163, 184, 0.15) !important;
        }

        [data-testid="stFileUploader"] label { color: #cbd5e1 !important; }
        .stAlert { color: #e2e8f0 !important; }

        .scanner-card, .batch-card {
            background: rgba(30, 41, 59, 0.80) !important;
            border-color: rgba(148, 163, 184, 0.10) !important;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.30) !important;
        }

        .stBarChart text { fill: #cbd5e1 !important; }
        .stRadio label, .stSlider label { color: #cbd5e1 !important; }
        .streamlit-expanderHeader { color: #f1f5f9 !important; }
        .stCaption, [data-testid="stCaptionContainer"] { color: #64748b !important; }
        .batch-progress-label { color: #94a3b8 !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ──────────────────────── helpers ────────────────────────────
@st.cache_resource
def load_pipeline() -> DetectionPipeline:
    return DetectionPipeline()


def object_rows(result: PipelineResult) -> list[dict[str, str | float]]:
    return [
        {
            "Label": obj.class_name,
            "Confidence": round(obj.confidence, 3),
            "Box": f"({obj.x1}, {obj.y1}) -> ({obj.x2}, {obj.y2})",
        }
        for obj in result.objects
    ]


def shape_rows(result: PipelineResult) -> list[dict[str, str | float]]:
    return [
        {
            "Shape": shape.shape_name,
            "Area": round(shape.area, 1),
            "Region": f"x={shape.x}, y={shape.y}, w={shape.w}, h={shape.h}",
        }
        for shape in result.shapes
    ]


def render_results(
    result: PipelineResult,
    input_image_bgr: np.ndarray,
    input_label: str,
    confidence: float,
    max_detections: int,
    min_shape_area: int,
    threshold_value: int,
    save_result: bool,
) -> None:
    """Render the full results dashboard for a single detection result."""
    original_rgb = bgr_to_rgb(input_image_bgr)
    annotated_rgb = bgr_to_rgb(result.annotated_image)

    # Build confidence heatmap
    all_detections = list(result.objects) + list(result.shapes)
    heatmap_bgr = generate_confidence_heatmap(input_image_bgr, all_detections)
    heatmap_rgb = bgr_to_rgb(heatmap_bgr)

    # Metrics
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Objects", len(result.objects))
    mc2.metric("Shapes", len(result.shapes))
    mc3.metric("Unique labels", len(result.object_counts))
    mc4.metric("Inference", f"{result.inference_seconds:.2f}s")

    # Image previews — now 4 columns with heatmap
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        st.subheader("Original")
        st.image(original_rgb, caption=input_label, use_container_width=True)
    with p2:
        st.subheader("Annotated")
        st.image(annotated_rgb, caption="Object and shape overlays", use_container_width=True)
    with p3:
        st.subheader("Confidence Heatmap")
        st.image(heatmap_rgb, caption="Detection intensity", use_container_width=True)
    with p4:
        st.subheader("Threshold Preview")
        st.image(result.threshold_preview, caption="Shape preprocessing", use_container_width=True)

    # Tabs
    overview_tab, objects_tab, shapes_tab = st.tabs(["Overview", "Objects", "Shapes"])

    with overview_tab:
        left_col, right_col = st.columns([1.1, 1.0])
        with left_col:
            st.subheader("Object Distribution")
            if result.object_counts:
                sorted_counts = sorted(result.object_counts.items(), key=lambda item: (-item[1], item[0]))
                st.bar_chart({label: count for label, count in sorted_counts})
                st.table([{"Label": label, "Count": count} for label, count in sorted_counts])
            else:
                st.info("No objects were detected with the current confidence threshold.")
        with right_col:
            st.subheader("Session Summary")
            st.write(f"Source file: `{input_label}`")
            st.write(f"Confidence threshold: `{confidence:.2f}`")
            st.write(f"Maximum detections: `{max_detections}`")
            st.write(f"Minimum shape area: `{min_shape_area}`")
            st.write(f"Shape threshold value: `{threshold_value}`")
            if result.object_counts:
                top_label = max(result.object_counts, key=result.object_counts.get)
                st.write(f"Most frequent object: `{top_label}`")

    with objects_tab:
        st.subheader("Detected Objects")
        if result.objects:
            st.table(object_rows(result))
        else:
            st.info("No common pretrained objects were detected.")

    with shapes_tab:
        st.subheader("Detected Shapes")
        if result.shapes:
            st.table(shape_rows(result))
        else:
            st.info("No geometric shapes were detected.")

    # Export
    st.subheader("Export Result")
    jpg_bytes = encode_image_to_jpg_bytes(result.annotated_image)
    ec1, ec2 = st.columns(2)
    with ec1:
        st.download_button(
            label="Download annotated image",
            data=jpg_bytes,
            file_name=f"{Path(input_label).stem}_annotated.jpg",
            mime="image/jpeg",
        )
    with ec2:
        if save_result:
            saved_path = save_output_image(result.annotated_image, OUTPUT_DIR, prefix="annotated")
            st.success(f"Saved to: {saved_path}")


# ──────────────────────── hero card ──────────────────────────
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">Object and Shape Detection</div>
        <div class="hero-subtitle">
            Upload images, capture from webcam, batch-process multiple files, or start a live scan.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ──────────────────────── sidebar ────────────────────────────
with st.sidebar:
    st.subheader("Detection Controls")
    confidence = st.slider("Object confidence", 0.10, 0.95, 0.35, 0.05)
    max_detections = st.slider("Max objects", 1, 100, 25, 1)
    min_shape_area = st.slider("Minimum shape area", 100, 10000, 700, 100)
    threshold_value = st.slider("Shape threshold", 50, 220, 120, 5)

    st.subheader("Input Source")
    source_option = st.radio(
        "Choose source",
        ["Upload Image", "Batch Processing", "Webcam Capture", "Live Webcam Scanner"],
        index=0,
    )

    st.subheader("Export")
    save_result = st.button("Save current result")
    st.caption(f"Output directory: `{OUTPUT_DIR}`")

    st.subheader("Tips")
    st.write("Lower confidence → more objects detected.")
    st.write("Raise min shape area → less contour noise.")
    if source_option == "Batch Processing":
        st.write("Upload multiple images or a .zip file to process them all at once and export a CSV report.")
    elif source_option == "Live Webcam Scanner":
        st.write("Streams your camera and runs detection on every frame in real time.")


# ──────────────────────────────────────────────────────────────
#  LIVE WEBCAM SCANNER
# ──────────────────────────────────────────────────────────────
if source_option == "Live Webcam Scanner":
    import threading
    import av
    from streamlit_webrtc import webrtc_streamer, WebRtcMode, VideoProcessorBase

    pipeline = load_pipeline()

    class _ScannerState:
        def __init__(self) -> None:
            self.lock = threading.Lock()
            self.n_objects: int = 0
            self.n_shapes: int = 0
            self.unique_labels: int = 0
            self.latest_frame: np.ndarray | None = None
            self.latest_result: PipelineResult | None = None

    if "scanner_state" not in st.session_state:
        st.session_state["scanner_state"] = _ScannerState()
    scanner_state: _ScannerState = st.session_state["scanner_state"]

    class DetectionProcessor(VideoProcessorBase):
        def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
            img_bgr = frame.to_ndarray(format="bgr24")
            result = pipeline.run(
                img_bgr,
                confidence=confidence,
                max_detections=max_detections,
                min_shape_area=min_shape_area,
                threshold_value=threshold_value,
            )
            with scanner_state.lock:
                scanner_state.n_objects = len(result.objects)
                scanner_state.n_shapes = len(result.shapes)
                scanner_state.unique_labels = len(result.object_counts)
                scanner_state.latest_frame = img_bgr.copy()
                scanner_state.latest_result = result
            return av.VideoFrame.from_ndarray(bgr_to_rgb(result.annotated_image), format="rgb24")

    st.markdown(
        '<div class="scanner-card"><span class="scanner-status">● LIVE</span>&nbsp; Real-time object and shape detection</div>',
        unsafe_allow_html=True,
    )

    webrtc_streamer(
        key="live-scanner",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=DetectionProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    )

    with scanner_state.lock:
        n_obj = scanner_state.n_objects
        n_shp = scanner_state.n_shapes
        n_lbl = scanner_state.unique_labels

    mc1, mc2, mc3 = st.columns(3)
    mc1.metric("Objects (live)", n_obj)
    mc2.metric("Shapes (live)", n_shp)
    mc3.metric("Unique Labels (live)", n_lbl)

    st.info("Adjust the sidebar sliders changes take effect on the next frame. Click **Capture Snapshot** for full analysis.")

    if st.button("Capture Snapshot", use_container_width=True):
        with scanner_state.lock:
            snap_frame = scanner_state.latest_frame
            snap_result = scanner_state.latest_result
        if snap_frame is not None and snap_result is not None:
            st.session_state["snapshot_frame"] = snap_frame
            st.session_state["snapshot_result"] = snap_result
            st.rerun()
        else:
            st.warning("No frame captured yet. Make sure the camera is active.")

    if "snapshot_result" in st.session_state and "snapshot_frame" in st.session_state:
        st.markdown("---")
        st.subheader("Snapshot Analysis")
        render_results(
            st.session_state["snapshot_result"],
            st.session_state["snapshot_frame"],
            "webcam_snapshot.jpg",
            confidence,
            max_detections,
            min_shape_area,
            threshold_value,
            save_result,
        )

    st.stop()


# ──────────────────────────────────────────────────────────────
#  BATCH PROCESSING
# ──────────────────────────────────────────────────────────────
if source_option == "Batch Processing":
    st.markdown(
        '<div class="batch-card">'
        '<div class="hero-title" style="font-size:1.3rem;">Batch Processing</div>'
        '<div class="hero-subtitle">Upload multiple images or a .zip archive. '
        'All files are processed with the current settings and you can export a CSV report.</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Upload images or a .zip file",
        type=["jpg", "jpeg", "png", "zip"],
        accept_multiple_files=True,
    )

    if not uploaded_files:
        st.info("Upload one or more images (JPG / PNG) or a .zip archive to begin batch processing.")
        st.stop()

    # Collect individual image bytes from uploads (expand .zip files)
    image_entries: list[tuple[str, bytes]] = []
    for uf in uploaded_files:
        if uf.name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(uf.read())) as zf:
                for name in zf.namelist():
                    if name.lower().endswith((".jpg", ".jpeg", ".png")):
                        image_entries.append((Path(name).name, zf.read(name)))
        else:
            image_entries.append((uf.name, uf.read()))

    if not image_entries:
        st.warning("No valid images found in the uploaded files.")
        st.stop()

    st.write(f"**{len(image_entries)} image(s)** queued for processing.")

    pipeline = load_pipeline()
    progress_bar = st.progress(0, text="Starting batch processing...")
    batch_results: list[tuple[str, np.ndarray, PipelineResult]] = []

    for idx, (name, raw_bytes) in enumerate(image_entries):
        progress_bar.progress(
            (idx + 1) / len(image_entries),
            text=f"Processing {idx + 1}/{len(image_entries)}: {name}",
        )
        try:
            img_bgr = bytes_to_bgr(raw_bytes)
            result = pipeline.run(
                img_bgr,
                confidence=confidence,
                max_detections=max_detections,
                min_shape_area=min_shape_area,
                threshold_value=threshold_value,
            )
            batch_results.append((name, img_bgr, result))
        except Exception:
            st.warning(f"Skipped `{name}` — could not decode or process.")

    progress_bar.empty()

    if not batch_results:
        st.error("None of the images could be processed.")
        st.stop()

    st.success(f"Processed **{len(batch_results)}** of {len(image_entries)} images.")

    # ── Summary metrics ──
    total_objects = sum(len(r.objects) for _, _, r in batch_results)
    total_shapes = sum(len(r.shapes) for _, _, r in batch_results)
    all_labels: dict[str, int] = {}
    for _, _, r in batch_results:
        for lbl, cnt in r.object_counts.items():
            all_labels[lbl] = all_labels.get(lbl, 0) + cnt
    avg_inference = np.mean([r.inference_seconds for _, _, r in batch_results])

    sm1, sm2, sm3, sm4 = st.columns(4)
    sm1.metric("Total Objects", total_objects)
    sm2.metric("Total Shapes", total_shapes)
    sm3.metric("Unique Labels", len(all_labels))
    sm4.metric("Avg Inference", f"{avg_inference:.2f}s")

    # ── Global object distribution ──
    if all_labels:
        st.subheader("Overall Object Distribution")
        sorted_labels = sorted(all_labels.items(), key=lambda x: (-x[1], x[0]))
        st.bar_chart({lbl: cnt for lbl, cnt in sorted_labels})

    # ── Per-image results ──
    st.subheader("Per-Image Results")
    for name, img_bgr, result in batch_results:
        with st.expander(f"**{name}** — {len(result.objects)} objects, {len(result.shapes)} shapes"):
            all_dets = list(result.objects) + list(result.shapes)
            heatmap_bgr = generate_confidence_heatmap(img_bgr, all_dets)
            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(bgr_to_rgb(img_bgr), caption="Original", use_container_width=True)
            with c2:
                st.image(bgr_to_rgb(result.annotated_image), caption="Annotated", use_container_width=True)
            with c3:
                st.image(bgr_to_rgb(heatmap_bgr), caption="Confidence Heatmap", use_container_width=True)
            if result.objects:
                st.table(object_rows(result))
            if result.shapes:
                st.table(shape_rows(result))

    # ── CSV export ──
    st.subheader("Export Batch Report")
    csv_buffer = io.StringIO()
    writer = csv.writer(csv_buffer)
    writer.writerow(["Image", "Type", "Label", "Confidence", "Region"])
    for name, _, result in batch_results:
        for obj in result.objects:
            writer.writerow([
                name, "Object", obj.class_name,
                round(obj.confidence, 3),
                f"({obj.x1},{obj.y1})->({obj.x2},{obj.y2})",
            ])
        for shape in result.shapes:
            writer.writerow([
                name, "Shape", shape.shape_name,
                "",
                f"x={shape.x},y={shape.y},w={shape.w},h={shape.h}",
            ])

    ec1, ec2 = st.columns(2)
    with ec1:
        st.download_button(
            label="Download CSV Report",
            data=csv_buffer.getvalue(),
            file_name="batch_detection_report.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with ec2:
        # ZIP of all annotated images
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for name, _, result in batch_results:
                jpg = encode_image_to_jpg_bytes(result.annotated_image)
                zf.writestr(f"{Path(name).stem}_annotated.jpg", jpg)
        st.download_button(
            label="Download All Annotated Images (.zip)",
            data=zip_buffer.getvalue(),
            file_name="batch_annotated_images.zip",
            mime="application/zip",
            use_container_width=True,
        )

    st.stop()


# ──────────────────────────────────────────────────────────────
#  UPLOAD IMAGE / WEBCAM CAPTURE (single image flow)
# ──────────────────────────────────────────────────────────────
image_bytes: bytes | None = None
input_label: str | None = None

if source_option == "Upload Image":
    uploaded_file = st.file_uploader("Upload a JPG or PNG image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image_bytes = uploaded_file.read()
        input_label = uploaded_file.name
else:
    webcam_frame = st.camera_input("Capture a frame from your webcam")
    if webcam_frame is not None:
        image_bytes = webcam_frame.read()
        input_label = "webcam_capture.jpg"

if image_bytes is None or input_label is None:
    st.info("Upload an image or capture one from your webcam to begin detection.")
    st.caption("The interface is loaded. Detection starts only after you provide an image.")
    st.stop()

try:
    with st.spinner("Loading detection models..."):
        pipeline = load_pipeline()

    input_image_bgr = bytes_to_bgr(image_bytes)

    with st.spinner("Running detection..."):
        result = pipeline.run(
            input_image_bgr,
            confidence=confidence,
            max_detections=max_detections,
            min_shape_area=min_shape_area,
            threshold_value=threshold_value,
        )
except Exception as exc:
    st.error("Detection failed for this image. Adjust the settings or verify the model setup.")
    st.exception(exc)
    st.stop()

render_results(
    result,
    input_image_bgr,
    input_label,
    confidence,
    max_detections,
    min_shape_area,
    threshold_value,
    save_result,
)
