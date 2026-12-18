"""Thin ipywidgets adapter; project, character and TTS logic lives in studio_core."""

from __future__ import annotations

import html
import json
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import ipywidgets as widgets
from IPython.display import Audio, FileLink, Video, clear_output, display
from pydantic import ValidationError

from studio_core.characters import CharacterError, CharacterStore
from studio_core.config import Settings
from studio_core.lipsync import (
    DEFAULT_JAW_OPEN_BY_SHAPE,
    LipSyncError,
    LipSyncService,
    RigMapping,
    RhubarbRunner,
    parse_json_object,
)
from studio_core.limits import (
    MAX_DIALOGUE_LINE_CHARS,
    MAX_SCRIPT_DIALOGUE_LINES,
    MAX_SCRIPT_PHYSICAL_LINES,
    MAX_SCRIPT_SOURCE_CHARS,
    MAX_SPEECH_SEGMENT_CHARS,
)
from studio_core.models import Job, Project, VoiceProfile
from studio_core.render_jobs import (
    BlenderRunner,
    RenderJob,
    RenderJobError,
    RenderOptions,
    SceneRenderService,
)
from studio_core.parler_backend import IndicParlerBackend
from studio_core.scripts import ScriptService, ScriptValidation, ScriptValidationError
from studio_core.speech_jobs import SpeechJobError, SpeechJobService
from studio_core.storage import ProjectStore, StorageError
from studio_core.tts import (
    DEFAULT_AUDITION_TEXT,
    TTSService,
    TTSError,
    VoiceCandidate,
    voice_candidates,
)
from studio_core.video_export import (
    MAX_EXPORT_MUSIC_BYTES,
    FFmpegRunner,
    VideoExportError,
    VideoExportJob,
    VideoExportOptions,
    VideoExportOutcome,
    VideoExportService,
)


MAX_NOTEBOOK_VIDEO_EMBED_BYTES = 48 * 1024 * 1024


def _uploaded_payload(value: Any) -> tuple[str, bytes]:
    """Read one ipywidgets 7/8 FileUpload value without using its name as a path."""
    if not value:
        raise CharacterError("Choose a character file first.")
    if isinstance(value, Mapping):
        records = [value] if "content" in value else list(value.values())
    else:
        records = list(value)
    if len(records) != 1 or not isinstance(records[0], Mapping):
        raise CharacterError("Choose exactly one file. Bundle .gltf sidecar files in a ZIP.")
    record = records[0]
    filename = record.get("name")
    content = record.get("content")
    if not isinstance(filename, str) or not isinstance(content, (bytes, bytearray, memoryview)):
        raise CharacterError(
            "The notebook did not receive a valid file payload; try uploading again."
        )
    return filename, bytes(content)


def _optional_uploaded_wav(value: Any) -> tuple[str, bytes] | None:
    """Read one optional ipywidgets 7/8 upload without trusting its filename as a path."""
    if not value:
        return None
    if isinstance(value, Mapping):
        records = [value] if "content" in value else list(value.values())
    else:
        records = list(value)
    if len(records) != 1 or not isinstance(records[0], Mapping):
        raise VideoExportError("Choose exactly one optional background-music WAV file.")
    record = records[0]
    filename = record.get("name")
    content = record.get("content")
    if not isinstance(filename, str) or not isinstance(content, (bytes, bytearray, memoryview)):
        raise VideoExportError("Notebook did not receive a valid music WAV upload.")
    if len(content) > MAX_EXPORT_MUSIC_BYTES:
        raise VideoExportError("Optional background music exceeds the 50 MiB upload limit.")
    return filename, content if isinstance(content, bytes) else bytes(content)


def launch(settings: Settings) -> None:
    """Render notebook controls; callbacks delegate all data operations to studio_core."""
    projects = ProjectStore(settings)
    characters = CharacterStore(settings, projects)
    script_service = ScriptService(projects, characters)
    active_project: Project | None = None
    tts_service: TTSService | None = None
    speech_job_service: SpeechJobService | None = None
    speech_job_worker: threading.Thread | None = None
    lip_sync_service: LipSyncService | None = None
    lip_sync_worker: threading.Thread | None = None
    scene_render_service: SceneRenderService | None = None
    scene_render_worker: threading.Thread | None = None
    video_export_service: VideoExportService | None = None
    video_export_worker: threading.Thread | None = None
    active_speech_job: tuple[str, str] | None = None
    last_audition: tuple[str, VoiceProfile, str] | None = None
    script_drafts: dict[str, str] = {}
    script_dirty = False
    script_loading = False

    project_name = widgets.Text(
        description="Name:", placeholder="New project", layout=widgets.Layout(width="60%")
    )
    create_button = widgets.Button(description="Create project", button_style="primary")
    project_picker = widgets.Dropdown(
        description="Project:", options=[], layout=widgets.Layout(width="75%")
    )
    refresh_projects = widgets.Button(description="Refresh list")
    open_button = widgets.Button(description="Open project")
    project_header = widgets.HTML()
    status = widgets.HTML()

    library_picker = widgets.Dropdown(
        description="Library:", options=[], layout=widgets.Layout(width="75%")
    )
    attach_button = widgets.Button(description="Add to project")
    attached_picker = widgets.Dropdown(
        description="In project:", options=[], layout=widgets.Layout(width="75%")
    )
    detach_button = widgets.Button(description="Remove from project")

    character_name = widgets.Text(
        description="Character:",
        placeholder="Defaults to filename",
        layout=widgets.Layout(width="75%"),
    )
    character_description = widgets.Textarea(
        description="Notes:",
        placeholder="Optional description",
        layout=widgets.Layout(width="90%", height="70px"),
    )
    character_file = widgets.FileUpload(
        accept=".glb,.gltf,.zip",
        multiple=False,
        description="Choose 3D file",
    )
    attach_after_upload = widgets.Checkbox(value=True, description="Also add to open project")
    upload_button = widgets.Button(description="Import character", button_style="success")

    script_editor = widgets.Textarea(
        description="Script:",
        placeholder="Rohit: नमस्ते! कहानी शुरू होती है।",
        layout=widgets.Layout(width="100%", height="220px"),
    )
    validate_script_button = widgets.Button(description="Validate preview", button_style="info")
    save_script_button = widgets.Button(description="Save valid script", button_style="success")
    script_status = widgets.HTML()
    script_preview = widgets.HTML()

    voice_character_picker = widgets.Dropdown(
        description="Character:", options=[], layout=widgets.Layout(width="75%")
    )
    voice_language = widgets.Dropdown(
        description="Speech:",
        options=[
            ("Hindi", "hi"),
            ("Hinglish · experimental", "hinglish"),
            ("Indian English", "en-IN"),
        ],
        value="hi",
        layout=widgets.Layout(width="65%"),
    )
    voice_seed = widgets.IntText(value=42, description="Seed:")
    voice_candidate_picker = widgets.Dropdown(
        description="Voice:", options=[], layout=widgets.Layout(width="75%")
    )
    voice_sample = widgets.Textarea(
        description="Sample:",
        value=DEFAULT_AUDITION_TEXT["hi"],
        layout=widgets.Layout(width="95%", height="90px"),
    )
    rights_acknowledgement = widgets.Checkbox(
        value=False,
        description="I reviewed the gated-model and unresolved output-rights notice below.",
        indent=False,
    )
    audition_button = widgets.Button(description="Audition selected voice", button_style="info")
    save_voice_button = widgets.Button(
        description="Save as character voice", button_style="success"
    )
    saved_voice_status = widgets.HTML()
    voice_status = widgets.HTML()
    voice_audio = widgets.Output(layout=widgets.Layout(border="1px solid #ddd", padding="8px"))
    voice_notice = widgets.HTML(
        "<div style='padding:8px;border-left:4px solid #b7791f'>"
        "<b>Optional gated model.</b> Install <code>requirements-tts.txt</code>, accept the "
        "Hugging Face model terms, and provide a read-only <code>HF_TOKEN</code> for this runtime. "
        "The first download is about 3.8 GB and is cached under Drive-backed DATA_DIR. "
        "The model card labels the weights Apache-2.0, but training-data/output licence questions "
        "remain open. Use auditions for evaluation; do not publish monetized output until rights "
        "are clarified. Hinglish quality is not guaranteed. Speaker labels are prompts, not identity "
        "or consent verification; do not use them to impersonate real people."
        "</div>"
    )

    speech_job_picker = widgets.Dropdown(
        description="Speech job:", options=[], layout=widgets.Layout(width="90%")
    )
    queue_speech_job_button = widgets.Button(description="Queue saved script", button_style="info")
    refresh_speech_jobs_button = widgets.Button(description="Refresh jobs")
    run_speech_job_button = widgets.Button(description="Start / resume", button_style="success")
    run_speech_job_button.disabled = True
    retry_speech_job_button = widgets.Button(
        description="Retry failed clips", button_style="warning"
    )
    retry_speech_job_button.disabled = True
    cancel_speech_job_button = widgets.Button(description="Cancel job", button_style="danger")
    cancel_speech_job_button.disabled = True
    speech_job_progress = widgets.IntProgress(
        value=0,
        min=0,
        max=1,
        description="Clips:",
        bar_style="",
        layout=widgets.Layout(width="95%"),
    )
    speech_job_status = widgets.HTML()
    speech_job_notice = widgets.HTML(
        "<div style='padding:8px;border-left:4px solid #3182ce'>"
        "Jobs snapshot the saved script and each attached speaker's saved voice. They generate "
        "one cached WAV per bounded dialogue segment and checkpoint a manifest under the project. "
        "Cancellation takes effect between clips; a clip already running cannot be interrupted. "
        "Jobs do not concatenate dialogue, render scenes, or export video. Keep one notebook "
        "runtime writing to a DATA_DIR; multi-runtime Drive locking has not been validated."
        "</div>"
    )
    lipsync_executable = widgets.Text(
        value="rhubarb",
        description="Rhubarb CLI:",
        placeholder="rhubarb or /content/tools/rhubarb",
        layout=widgets.Layout(width="95%"),
    )
    lipsync_recognizer = widgets.Dropdown(
        description="Recognizer:",
        options=[
            ("Phonetic · non-English option, less precise", "phonetic"),
            ("PocketSphinx · English only", "pocketSphinx"),
        ],
        value="phonetic",
        layout=widgets.Layout(width="80%"),
    )
    lipsync_dialog_hint = widgets.Checkbox(
        value=False,
        description="Pass the saved segment text as a matching English dialog hint",
        indent=False,
    )
    lipsync_unit_picker = widgets.Dropdown(
        description="Completed clip:", options=[], layout=widgets.Layout(width="95%")
    )
    lipsync_notice = widgets.HTML(
        "<div style='padding:8px;border-left:4px solid #b7791f'>"
        "<b>Optional local tool.</b> Rhubarb is not bundled or installed by pip; install a trusted "
        "official CLI separately and point to it above. PocketSphinx is for English. Rhubarb's "
        "phonetic recognizer is language-independent but less precise; Hindi/Hinglish quality is "
        "not established here. This produces cue JSON only and does not inspect or animate a rig. "
        "Never run an executable you do not trust."
        "</div>"
    )
    rig_mode_picker = widgets.Dropdown(
        description="Rig mode:",
        options=[
            ("Static / no rig output", "static"),
            ("Jaw control (manual name)", "jaw"),
            ("Morph targets (manual names)", "morph_targets"),
        ],
        value="static",
        layout=widgets.Layout(width="80%"),
    )
    morph_targets_editor = widgets.Textarea(
        description="Shape map JSON:",
        value="{}",
        placeholder='{"X": "Mouth_Rest", "A": "Mouth_Closed", "D": "Mouth_Open"}',
        layout=widgets.Layout(width="100%", height="100px"),
    )
    jaw_target_editor = widgets.Text(
        description="Jaw control:",
        placeholder="Exact rig control name (inspect your asset yourself)",
        layout=widgets.Layout(width="95%"),
    )
    jaw_weights_editor = widgets.Textarea(
        description="Jaw levels:",
        value=json.dumps(DEFAULT_JAW_OPEN_BY_SHAPE, indent=2),
        layout=widgets.Layout(width="100%", height="150px"),
    )
    load_rig_mapping_button = widgets.Button(description="Load saved mapping")
    save_rig_mapping_button = widgets.Button(description="Save mapping", button_style="success")
    analyze_lipsync_button = widgets.Button(description="Analyze selected WAV", button_style="info")
    analyze_lipsync_button.disabled = True
    rig_mapping_status = widgets.HTML()
    lipsync_status = widgets.HTML()
    lipsync_output = widgets.Output(layout=widgets.Layout(border="1px solid #ddd", padding="8px"))
    rig_mapping_notice = widgets.HTML(
        "<div style='padding:8px;border-left:4px solid #3182ce'>"
        "Mappings are user-authored and saved per character, tied to the imported asset hash. "
        "The app does not enumerate glTF morph targets/bones or confirm target names. Morph cues "
        "that are not mapped fall back to static for that interval; jaw weights are adjustable "
        "0–1 heuristics, not a validated animation curve. With no mapping, output is static. "
        "The JSON is an interchange cue/action document, not a Blender render or applied animation."
        "</div>"
    )

    blender_executable = widgets.Text(
        value="blender",
        description="Blender 5.3.x:",
        placeholder="blender or /content/tools/blender",
        layout=widgets.Layout(width="95%"),
    )
    scene_render_job_picker = widgets.Dropdown(
        description="Render job:", options=[], layout=widgets.Layout(width="90%")
    )
    scene_camera_picker = widgets.Dropdown(
        description="Camera:",
        options=[("Medium", "medium"), ("Wide", "wide"), ("Close", "close")],
        value="medium",
        layout=widgets.Layout(width="65%"),
    )
    scene_background_color = widgets.Text(
        value="#26364A", description="World #RRGGBB:", layout=widgets.Layout(width="65%")
    )
    scene_resolution_picker = widgets.Dropdown(
        description="Resolution:",
        options=[
            ("480 × 270 · smoke test", "480x270"),
            ("640 × 360", "640x360"),
            ("960 × 540", "960x540"),
        ],
        value="640x360",
        layout=widgets.Layout(width="75%"),
    )
    scene_fps_picker = widgets.Dropdown(
        description="FPS:", options=[12, 24], value=12, layout=widgets.Layout(width="45%")
    )
    scene_duration = widgets.IntSlider(
        value=2,
        min=1,
        max=10,
        step=1,
        description="Seconds:",
        continuous_update=False,
        layout=widgets.Layout(width="90%"),
    )
    scene_device_picker = widgets.Dropdown(
        description="Cycles device:",
        options=[
            ("Auto · try GPU, fall back to CPU", "auto"),
            ("CPU", "cpu"),
            ("GPU · fail if unavailable", "gpu"),
        ],
        value="auto",
        layout=widgets.Layout(width="90%"),
    )
    scene_use_lipsync = widgets.Checkbox(
        value=True,
        description="Use saved Phase 6 cues when available (morph targets only)",
        indent=False,
    )
    scene_trust_acknowledgement = widgets.Checkbox(
        value=False,
        description="I own/have rights to this GLB, trust it and the Blender binary, and understand this is not a malware sandbox.",
        indent=False,
    )
    create_scene_render_button = widgets.Button(
        description="Queue scene render", button_style="info"
    )
    refresh_scene_renders_button = widgets.Button(description="Refresh render jobs")
    render_next_chunk_button = widgets.Button(
        description="Preflight / render next chunk", button_style="success"
    )
    render_next_chunk_button.disabled = True
    scene_render_progress = widgets.IntProgress(
        value=0,
        min=0,
        max=1,
        description="Chunks:",
        bar_style="",
        layout=widgets.Layout(width="95%"),
    )
    scene_render_status = widgets.HTML()
    scene_render_output = widgets.Output(
        layout=widgets.Layout(border="1px solid #ddd", padding="8px")
    )
    scene_render_notice = widgets.HTML(
        "<div style='padding:8px;border-left:4px solid #b7791f'>"
        "<b>Phase 7 prototype · one speaker/clip, still-image sequence only.</b> Uses one attached, "
        "hash-verified self-contained GLB (not .gltf/ZIP), a generated floor/world/camera/three lights, "
        "and optional gentle whole-character idle motion. Saved morph cues are applied only when an "
        "exact shape-key name exists; jaw cues remain static. Each button click renders one checkpointed "
        "chunk of at most 24 PNG frames. Blender 5.3.x is a separate trusted executable; nothing is "
        "downloaded or installed. The subprocess uses factory startup, disabled autoexec, Blender offline "
        "mode, no-shell invocation, a 300-second timeout, and POSIX CPU/address-space/file-size limits. "
        "These are best-effort guards, <b>not</b> an OS malware sandbox. Never submit untrusted GLBs or "
        "executables, and keep credentials out of the runtime. No MP4/audio muxing is included."
        "</div>"
    )

    ffmpeg_executable = widgets.Text(
        value="ffmpeg",
        description="FFmpeg:",
        placeholder="ffmpeg or /usr/bin/ffmpeg",
        layout=widgets.Layout(width="90%"),
    )
    ffprobe_executable = widgets.Text(
        value="",
        description="ffprobe (optional):",
        placeholder="auto-detect sibling or ffprobe on PATH",
        layout=widgets.Layout(width="90%"),
    )
    export_video_codec = widgets.Dropdown(
        options=[
            ("libx264 · default; falls back to VP9/AV1 if missing", "libx264"),
            ("VP9 · libvpx-vp9", "libvpx-vp9"),
            ("AV1 · libsvtav1", "libsvtav1"),
        ],
        value="libx264",
        description="Video codec:",
        layout=widgets.Layout(width="90%"),
    )
    export_music_upload = widgets.FileUpload(
        accept=".wav",
        multiple=False,
        description="Optional music WAV",
    )
    export_music_gain = widgets.FloatSlider(
        value=0.12,
        min=0.0,
        max=0.30,
        step=0.01,
        description="Music gain:",
        readout_format=".2f",
        continuous_update=False,
        layout=widgets.Layout(width="90%"),
    )
    export_job_picker = widgets.Dropdown(
        description="MP4 export:", options=[], layout=widgets.Layout(width="90%")
    )
    export_rights_acknowledgement = widgets.Checkbox(
        value=False,
        description=(
            "I have rights to the selected media, trust any uploaded WAV and FFmpeg/ffprobe, and understand "
            "speech-output rights are not cleared here."
        ),
        indent=False,
    )
    queue_video_export_button = widgets.Button(
        description="Queue MP4 from selected render", button_style="info"
    )
    refresh_video_exports_button = widgets.Button(description="Refresh MP4 exports")
    run_video_export_button = widgets.Button(
        description="Validate & build MP4", button_style="success"
    )
    run_video_export_button.disabled = True
    video_export_status = widgets.HTML()
    video_export_output = widgets.Output(
        layout=widgets.Layout(border="1px solid #ddd", padding="8px")
    )
    video_export_notice = widgets.HTML(
        "<div style='padding:8px;border-left:4px solid #805ad5'>"
        "<b>Phase 8 prototype · one completed Phase 7 render job/one speech segment.</b> Produces a "
        "short MP4 with H.264 (default), VP9 or AV1 video plus AAC audio; if libx264 is absent, the "
        "default falls back to an available VP9/AV1 encoder. Optional music is one rights-cleared, trusted PCM WAV (50 MiB / 120 s cap), "
        "looped or trimmed to the shot, mixed at a bounded level and passed through a limiter. "
        "FFmpeg/ffprobe are user-installed, trusted executables; this project does not download them. "
        "Only fixed argv/options are used (no shell or custom filters); the child process has time, "
        "memory, file-size and log bounds. The MP4 is probed for codecs, streams, size, frame rate, "
        "dimensions and duration, then hash-checked before playback/download. This is not a sandbox; "
        "local mocks do not establish build/licence compatibility or output rights."
        "</div>"
    )

    project_panel = widgets.VBox(
        [
            project_header,
            widgets.HTML("<b>Reuse a character from the shared DATA_DIR library</b>"),
            widgets.HBox([library_picker, attach_button]),
            widgets.HTML("<b>Characters attached to this project</b>"),
            widgets.HBox([attached_picker, detach_button]),
            widgets.HTML("<b>Import a user-created character</b>"),
            character_name,
            character_description,
            character_file,
            attach_after_upload,
            upload_button,
            widgets.HTML(
                "Accepted: self-contained .glb/.gltf or a .zip with one .gltf root and its referenced files. "
                "Upload limit: 100 MiB; extracted ZIP limit: 300 MiB."
            ),
            widgets.HTML("<hr><h4>Script workspace</h4>"),
            script_editor,
            widgets.HTML(
                "One utterance per nonblank line, exactly <code>Character Name: dialogue</code>. "
                "Speaker names must match a character attached to this project (case-insensitive); "
                "blank lines are ignored. No aliases or stage-direction syntax; character names "
                "cannot contain ':', but later colons in dialogue are allowed. Limits: "
                f"{MAX_SCRIPT_SOURCE_CHARS:,} source characters, "
                f"{MAX_SCRIPT_PHYSICAL_LINES:,} physical/{MAX_SCRIPT_DIALOGUE_LINES:,} dialogue lines, "
                f"{MAX_DIALOGUE_LINE_CHARS:,} characters per utterance, and "
                f"{MAX_SPEECH_SEGMENT_CHARS:,} characters per segment. "
                "Segment counts are size estimates, not duration estimates."
            ),
            widgets.HBox([validate_script_button, save_script_button]),
            script_status,
            script_preview,
            widgets.HTML("<hr><h4>Voice audition and selection</h4>"),
            voice_character_picker,
            widgets.HBox([voice_language, voice_seed]),
            voice_candidate_picker,
            voice_sample,
            rights_acknowledgement,
            widgets.HBox([audition_button, save_voice_button]),
            saved_voice_status,
            voice_status,
            voice_audio,
            voice_notice,
            widgets.HTML("<hr><h4>Resumable speech jobs</h4>"),
            speech_job_notice,
            speech_job_picker,
            widgets.HBox([queue_speech_job_button, refresh_speech_jobs_button]),
            widgets.HBox(
                [run_speech_job_button, retry_speech_job_button, cancel_speech_job_button]
            ),
            speech_job_progress,
            speech_job_status,
            widgets.HTML("<hr><h4>Phase 6 · lip-sync cue analysis and rig mapping</h4>"),
            lipsync_notice,
            lipsync_unit_picker,
            lipsync_executable,
            lipsync_recognizer,
            lipsync_dialog_hint,
            widgets.HTML("<b>Explicit per-character mapping</b>"),
            rig_mapping_notice,
            rig_mode_picker,
            morph_targets_editor,
            jaw_target_editor,
            jaw_weights_editor,
            widgets.HBox([load_rig_mapping_button, save_rig_mapping_button]),
            rig_mapping_status,
            analyze_lipsync_button,
            lipsync_status,
            lipsync_output,
            widgets.HTML("<hr><h4>Phase 7 · scene assembly and checkpointed Blender render</h4>"),
            scene_render_notice,
            blender_executable,
            widgets.HTML("<b>Scene source</b> · use the selected completed clip above"),
            widgets.HBox([scene_camera_picker, scene_background_color]),
            widgets.HBox([scene_resolution_picker, scene_fps_picker]),
            scene_duration,
            scene_device_picker,
            scene_use_lipsync,
            scene_trust_acknowledgement,
            widgets.HBox([create_scene_render_button, refresh_scene_renders_button]),
            scene_render_job_picker,
            render_next_chunk_button,
            scene_render_progress,
            scene_render_status,
            scene_render_output,
            widgets.HTML("<hr><h4>Phase 8 · audio mix and MP4 export</h4>"),
            video_export_notice,
            ffmpeg_executable,
            ffprobe_executable,
            export_video_codec,
            widgets.HTML("<b>Optional background music</b> · leave empty for dialogue-only export"),
            export_music_upload,
            export_music_gain,
            export_rights_acknowledgement,
            widgets.HBox([queue_video_export_button, refresh_video_exports_button]),
            export_job_picker,
            run_video_export_button,
            video_export_status,
            video_export_output,
        ],
        layout=widgets.Layout(display="none", border="1px solid #ddd", padding="12px"),
    )

    def set_status(message: str, *, is_error: bool = False) -> None:
        color = "#a00" if is_error else "#176b35"
        status.value = f'<span style="color:{color}">{html.escape(message)}</span>'

    def set_voice_status(message: str, *, is_error: bool = False) -> None:
        color = "#a00" if is_error else "#176b35"
        voice_status.value = f'<span style="color:{color}">{html.escape(message)}</span>'

    def set_script_status(message: str, *, is_error: bool = False) -> None:
        color = "#a00" if is_error else "#176b35"
        script_status.value = f'<span style="color:{color}">{html.escape(message)}</span>'

    def render_script_validation(result: ScriptValidation, *, saved: bool = False) -> None:
        if result.valid:
            heading = "Saved script and parsed lines" if saved else "Valid preview — not saved"
            color = "#176b35"
        else:
            heading = "Script needs fixes"
            color = "#a00"
        summary = (
            f"{result.source_characters:,} source characters · {result.word_count:,} words · "
            f"{len(result.lines):,} parsed line(s) · {result.segment_count:,} speech segment(s) · "
            f"{len(result.issues):,} issue(s). Segments are capped at "
            f"{MAX_SPEECH_SEGMENT_CHARS:,} characters; no speech duration "
            "is estimated."
        )
        script_status.value = (
            f'<span style="color:{color}"><b>{html.escape(heading)}</b> · '
            f"{html.escape(summary)}</span>"
        )

        sections: list[str] = []
        if result.issues:
            sections.append("<h5>Validation issues</h5><ul>")
            for issue in result.issues[:80]:
                location = f"Line {issue.line_number}" if issue.line_number else "Script"
                sections.append(
                    f"<li><b>{html.escape(location)}:</b> {html.escape(issue.message)}</li>"
                )
            if len(result.issues) > 80:
                sections.append(f"<li>And {len(result.issues) - 80:,} more issue(s).</li>")
            sections.append("</ul>")

        if result.lines:
            names: dict[str, str] = {}
            if active_project is not None:
                try:
                    names = {
                        str(character.id): character.name
                        for character in characters.list_project_characters(active_project.id)
                    }
                except StorageError:
                    names = {}
            preview_line_count = min(len(result.lines), 20)
            sections.append(f"<h5>Dialogue preview · first {preview_line_count} line(s)</h5><ol>")
            for line in result.lines[:20]:
                speaker = names.get(str(line.character_id), str(line.character_id)[:8])
                segment_rows = "".join(
                    f"<li><b>Segment {index} ({len(segment.text)} chars):</b> "
                    f"{html.escape(segment.text)}</li>"
                    for index, segment in enumerate(line.segments, start=1)
                )
                sections.append(
                    f"<li><b>Line {line.line_number} · {html.escape(speaker)}</b> · "
                    f"{len(line.segments)} segment(s)<ul>{segment_rows}</ul></li>"
                )
            if len(result.lines) > 20:
                sections.append(f"<li>And {len(result.lines) - 20:,} more parsed line(s).</li>")
            sections.append("</ol>")
        script_preview.value = (
            "<div style='max-height:420px;overflow:auto;padding:8px;border:1px solid #ddd'>"
            + "".join(sections)
            + "</div>"
        )

    def refresh_project_options(selected_id: str | None = None) -> None:
        all_projects = projects.list_projects()
        project_picker.options = [(item.name, str(item.id)) for item in all_projects]
        if selected_id and any(str(item.id) == selected_id for item in all_projects):
            project_picker.value = selected_id
        elif project_picker.options and project_picker.value not in [
            value for _, value in project_picker.options
        ]:
            project_picker.value = project_picker.options[0][1]

    def refresh_voice_candidates() -> tuple[VoiceCandidate, ...]:
        try:
            candidates = voice_candidates(voice_language.value, voice_seed.value)
            voice_candidate_picker.options = [
                (
                    f"{candidate.profile.speaker_name}"
                    f"{' · recommended' if candidate.recommended else ''}",
                    index,
                )
                for index, candidate in enumerate(candidates)
            ]
            if voice_candidate_picker.value not in range(len(candidates)):
                voice_candidate_picker.value = 0
            return candidates
        except StorageError as exc:
            voice_candidate_picker.options = []
            set_voice_status(str(exc), is_error=True)
            return ()

    def update_saved_voice_status() -> None:
        if voice_character_picker.value is None:
            saved_voice_status.value = ""
            return
        try:
            character = characters.load(voice_character_picker.value)
            if character.voice is None:
                saved_voice_status.value = "<span>No voice saved for this character.</span>"
                return
            profile = character.voice
            saved_voice_status.value = (
                f"<span>Saved voice: <b>{html.escape(profile.speaker_name)}</b> · "
                f"{html.escape(profile.language)} · seed {profile.seed} · model "
                f"{html.escape(profile.model_revision or 'unspecified')}</span>"
            )
        except StorageError as exc:
            saved_voice_status.value = f'<span style="color:#a00">{html.escape(str(exc))}</span>'

    def refresh_character_options() -> None:
        if active_project is None:
            return
        all_characters = characters.list_characters()
        attached = characters.list_project_characters(active_project.id)
        previous_voice_character = voice_character_picker.value
        project_options = [(item.name, str(item.id)) for item in attached]
        project_ids = [value for _, value in project_options]
        library_picker.options = [
            (f"{item.name} · {item.asset_format.upper()}", str(item.id)) for item in all_characters
        ]
        attached_picker.options = project_options
        voice_character_picker.options = project_options
        if previous_voice_character in project_ids:
            voice_character_picker.value = previous_voice_character
        elif project_ids:
            voice_character_picker.value = project_ids[0]
        project_header.value = (
            f"<h4>Open project: {html.escape(active_project.name)}"
            f" <small>({active_project.id})</small></h4>"
            f"<span>{len(attached)} character(s) attached · shared library: "
            f"{len(all_characters)}</span>"
        )
        update_saved_voice_status()

    def activate_project(project: Project) -> None:
        nonlocal active_project, script_dirty, script_loading
        previous_project_id = str(active_project.id) if active_project is not None else None
        previous_character_ids = (
            tuple(active_project.character_ids) if active_project is not None else ()
        )
        project_id = str(project.id)
        if active_project is not None and previous_project_id != project_id and script_dirty:
            script_drafts[previous_project_id] = script_editor.value

        active_project = project
        project_panel.layout.display = ""
        refresh_project_options(project_id)
        refresh_character_options()

        if previous_project_id != project_id:
            draft = script_drafts.get(project_id, project.script)
            script_loading = True
            script_editor.value = draft
            script_loading = False
            script_dirty = draft != project.script
            script_preview.value = ""
            if script_dirty:
                set_script_status("Restored an unsaved notebook draft; validate before saving.")
            elif project.script:
                result = script_service.validate(project.id, project.script)
                matches_saved_lines = result.valid and project.script_lines == list(result.lines)
                render_script_validation(result, saved=matches_saved_lines)
            else:
                set_script_status("No script is saved for this project yet.")
        elif previous_character_ids != tuple(project.character_ids):
            script_preview.value = ""
            set_script_status(
                "Attached characters changed; validate the script again before saving."
            )
        refresh_speech_job_options()
        refresh_scene_render_jobs()
        refresh_video_export_jobs()

    def get_tts_service() -> TTSService:
        nonlocal tts_service
        if tts_service is None:
            backend = IndicParlerBackend(
                cache_dir=settings.cache_dir / "huggingface",
                data_root=settings.data_dir,
            )
            tts_service = TTSService(settings, characters, backend)
        return tts_service

    def get_speech_job_service() -> SpeechJobService:
        nonlocal speech_job_service
        if speech_job_service is None:
            speech_job_service = SpeechJobService(projects, characters, get_tts_service)
        return speech_job_service

    def get_lipsync_service() -> LipSyncService:
        nonlocal lip_sync_service
        if lip_sync_service is None:
            lip_sync_service = LipSyncService(
                projects,
                characters,
                get_speech_job_service(),
                runner_factory=RhubarbRunner,
            )
        return lip_sync_service

    def get_scene_render_service() -> SceneRenderService:
        nonlocal scene_render_service
        if scene_render_service is None:
            scene_render_service = SceneRenderService(
                projects,
                characters,
                get_speech_job_service(),
                runner_factory=BlenderRunner,
            )
        return scene_render_service

    def get_video_export_service() -> VideoExportService:
        nonlocal video_export_service
        if video_export_service is None:
            video_export_service = VideoExportService(
                projects,
                get_speech_job_service(),
                get_scene_render_service(),
                runner_factory=FFmpegRunner,
            )
        return video_export_service

    def set_lipsync_status(message: str, *, is_error: bool = False) -> None:
        color = "#a00" if is_error else "#176b35"
        lipsync_status.value = f'<span style="color:{color}">{html.escape(message)}</span>'

    def set_rig_mapping_status(message: str, *, is_error: bool = False) -> None:
        color = "#a00" if is_error else "#176b35"
        rig_mapping_status.value = f'<span style="color:{color}">{html.escape(message)}</span>'

    def set_speech_job_status(message: str, *, is_error: bool = False) -> None:
        color = "#a00" if is_error else "#176b35"
        speech_job_status.value = f'<span style="color:{color}">{html.escape(message)}</span>'

    def set_scene_render_status(message: str, *, is_error: bool = False) -> None:
        color = "#a00" if is_error else "#176b35"
        scene_render_status.value = f'<span style="color:{color}">{html.escape(message)}</span>'

    def render_scene_job(job: RenderJob, message: str | None = None) -> None:
        scene_render_progress.max = max(job.total_chunks, 1)
        scene_render_progress.value = min(job.completed_chunks, scene_render_progress.max)
        scene_render_progress.bar_style = {
            "completed": "success",
            "failed": "danger",
            "interrupted": "warning",
            "running": "info",
        }.get(job.status, "")
        summary = (
            f"Render {str(job.id)[:8]} · {job.status} · {job.stage} · "
            f"{job.completed_chunks}/{job.total_chunks} chunks verified"
        )
        if job.blender_version:
            summary += f" · Blender {job.blender_version}"
        if job.error:
            summary += f" · {job.error}"
        if message:
            summary = f"{message} {summary}"
        set_scene_render_status(summary, is_error=job.status == "failed")

    def set_video_export_status(message: str, *, is_error: bool = False) -> None:
        color = "#a00" if is_error else "#176b35"
        video_export_status.value = f'<span style="color:{color}">{html.escape(message)}</span>'

    def render_video_export_job(job: VideoExportJob, message: str | None = None) -> None:
        summary = f"Export {str(job.id)[:8]} · {job.status} · {job.stage}"
        if job.ffmpeg_version:
            summary += f" · FFmpeg {job.ffmpeg_version}"
        if job.video_codec:
            summary += f" · video {job.video_codec}"
        if job.output_byte_size is not None:
            summary += f" · {job.output_byte_size / (1024 * 1024):.2f} MiB"
        if job.error:
            summary += f" · {job.error}"
        if message:
            summary = f"{message} {summary}"
        set_video_export_status(summary, is_error=job.status == "failed")

    def display_verified_video(path: Path) -> None:
        with video_export_output:
            clear_output(wait=True)
            size = path.stat().st_size
            if size <= MAX_NOTEBOOK_VIDEO_EMBED_BYTES:
                display(Video(filename=str(path), embed=True))
            else:
                print("Inline playback is disabled for this MP4 to avoid a large notebook payload.")
            display(FileLink(str(path)))
            print(f"Verified MP4 · {size / (1024 * 1024):.2f} MiB")

    def update_video_export_buttons() -> None:
        worker_active = video_export_worker is not None and video_export_worker.is_alive()
        queue_video_export_button.disabled = (
            worker_active or active_project is None or scene_render_job_picker.value is None
        )
        if active_project is None or export_job_picker.value is None or worker_active:
            run_video_export_button.disabled = True
            return
        try:
            job = get_video_export_service().get(active_project.id, export_job_picker.value)
            run_video_export_button.disabled = job.status == "completed"
        except StorageError:
            run_video_export_button.disabled = True

    def refresh_video_export_jobs(selected_id: str | None = None) -> None:
        if active_project is None:
            export_job_picker.options = []
            export_job_picker.value = None
            video_export_status.value = "<span>Open a project to build an MP4.</span>"
            with video_export_output:
                clear_output(wait=True)
            update_video_export_buttons()
            return
        try:
            service = get_video_export_service()
            if video_export_worker is None or not video_export_worker.is_alive():
                service.recover_interrupted(active_project.id)
            jobs = service.list(active_project.id)
            options = [
                (
                    f"{job.created_at.astimezone().strftime('%Y-%m-%d %H:%M')} · "
                    f"{job.status} · {job.id}",
                    str(job.id),
                )
                for job in jobs
            ]
            valid_ids = [value for _, value in options]
            previous = str(export_job_picker.value) if export_job_picker.value else None
            export_job_picker.options = options
            chosen = selected_id if selected_id in valid_ids else previous
            if chosen not in valid_ids:
                chosen = valid_ids[-1] if valid_ids else None
            export_job_picker.value = chosen
            if chosen is None:
                video_export_status.value = "<span>No MP4 exports have been queued.</span>"
                with video_export_output:
                    clear_output(wait=True)
            else:
                job = service.get(active_project.id, chosen)
                render_video_export_job(job)
                if job.status == "completed":
                    display_verified_video(service.get_verified_output(active_project.id, chosen))
                else:
                    with video_export_output:
                        clear_output(wait=True)
            update_video_export_buttons()
        except StorageError as exc:
            set_video_export_status(str(exc), is_error=True)
            update_video_export_buttons()

    def update_scene_render_buttons() -> None:
        worker_active = scene_render_worker is not None and scene_render_worker.is_alive()
        create_scene_render_button.disabled = (
            worker_active
            or active_project is None
            or speech_job_picker.value is None
            or lipsync_unit_picker.value is None
        )
        if active_project is None or scene_render_job_picker.value is None or worker_active:
            render_next_chunk_button.disabled = True
            return
        try:
            job = get_scene_render_service().get(active_project.id, scene_render_job_picker.value)
            render_next_chunk_button.disabled = job.status == "completed"
        except StorageError:
            render_next_chunk_button.disabled = True

    def refresh_scene_render_jobs(selected_id: str | None = None) -> None:
        if active_project is None:
            scene_render_job_picker.options = []
            scene_render_job_picker.value = None
            scene_render_progress.value = 0
            scene_render_progress.max = 1
            scene_render_status.value = "<span>Open a project to queue a scene render.</span>"
            update_scene_render_buttons()
            return
        try:
            service = get_scene_render_service()
            if scene_render_worker is None or not scene_render_worker.is_alive():
                service.recover_interrupted(active_project.id)
            jobs = service.list(active_project.id)
            options = [
                (
                    f"{job.created_at.astimezone().strftime('%Y-%m-%d %H:%M')} · "
                    f"{job.status} · {job.completed_chunks}/{job.total_chunks} chunks",
                    str(job.id),
                )
                for job in jobs
            ]
            valid_ids = [value for _, value in options]
            previous = str(scene_render_job_picker.value) if scene_render_job_picker.value else None
            scene_render_job_picker.options = options
            chosen = selected_id if selected_id in valid_ids else previous
            if chosen not in valid_ids:
                chosen = valid_ids[-1] if valid_ids else None
            scene_render_job_picker.value = chosen
            if chosen is None:
                scene_render_progress.value = 0
                scene_render_progress.max = 1
                scene_render_status.value = "<span>No scene-render jobs have been queued.</span>"
                with scene_render_output:
                    clear_output(wait=True)
            else:
                job = service.get(active_project.id, chosen)
                render_scene_job(job)
                frames = service.list_verified_frames(active_project.id, chosen)
                if frames:
                    with scene_render_output:
                        clear_output(wait=True)
                        display(FileLink(str(frames[-1])))
                        print(
                            f"Last verified frame · {len(frames)} frame(s) saved under the project."
                        )
            update_scene_render_buttons()
        except StorageError as exc:
            set_scene_render_status(str(exc), is_error=True)
            update_scene_render_buttons()

    def render_speech_job(job: Job, message: str | None = None) -> None:
        speech_job_progress.value = 0
        speech_job_progress.max = max(job.total_units, 1)
        speech_job_progress.value = min(job.completed_units, speech_job_progress.max)
        speech_job_progress.bar_style = {
            "completed": "success",
            "failed": "danger",
            "cancelled": "warning",
            "interrupted": "warning",
            "running": "info",
        }.get(job.status, "")
        summary = (
            f"Job {str(job.id)[:8]} · project {str(job.project_id)[:8]} · {job.status} · "
            f"{job.stage} · {job.completed_units:,}/{job.total_units:,} clips complete · "
            f"{job.failed_units:,} failed clip(s)."
        )
        if job.error:
            summary += f" {job.error}"
        if message:
            summary = f"{message} {summary}"
        set_speech_job_status(summary, is_error=job.status == "failed")

    def update_speech_job_buttons() -> None:
        if active_project is None or speech_job_picker.value is None:
            run_speech_job_button.disabled = True
            retry_speech_job_button.disabled = True
            cancel_speech_job_button.disabled = True
            return
        try:
            selected_job = get_speech_job_service().get(active_project.id, speech_job_picker.value)
        except StorageError:
            run_speech_job_button.disabled = True
            retry_speech_job_button.disabled = True
            cancel_speech_job_button.disabled = True
            return
        worker_active = speech_job_worker is not None and speech_job_worker.is_alive()
        run_speech_job_button.disabled = worker_active or selected_job.status not in {
            "pending",
            "cancelled",
            "interrupted",
        }
        retry_speech_job_button.disabled = worker_active or selected_job.status != "failed"
        cancel_speech_job_button.disabled = selected_job.status not in {
            "pending",
            "running",
            "interrupted",
        }

    def refresh_speech_job_options(selected_id: str | None = None) -> None:
        if active_project is None:
            speech_job_picker.options = []
            speech_job_picker.value = None
            update_speech_job_buttons()
            refresh_lipsync_units()
            return
        try:
            service = get_speech_job_service()
            service.recover_interrupted(active_project.id)
            jobs = service.list(active_project.id)
            options = [
                (
                    f"{job.created_at.astimezone().strftime('%Y-%m-%d %H:%M')} · "
                    f"{job.status} · {job.completed_units}/{job.total_units} clips",
                    str(job.id),
                )
                for job in jobs
            ]
            valid_ids = [value for _, value in options]
            previous = str(speech_job_picker.value) if speech_job_picker.value else None
            speech_job_picker.options = options
            chosen = selected_id if selected_id in valid_ids else previous
            if chosen not in valid_ids:
                chosen = valid_ids[-1] if valid_ids else None
            speech_job_picker.value = chosen
            if chosen is not None:
                selected_job = service.get(active_project.id, chosen)
                render_speech_job(selected_job)
            elif active_speech_job is None:
                speech_job_progress.value = 0
                speech_job_progress.max = 1
                speech_job_status.value = "<span>No speech jobs have been queued.</span>"
            update_speech_job_buttons()
            refresh_lipsync_units()
        except StorageError as exc:
            set_speech_job_status(str(exc), is_error=True)
            update_speech_job_buttons()
            refresh_lipsync_units()

    def refresh_lipsync_units(selected_unit_id: str | None = None) -> None:
        """Offer only manifest-completed clip references; hashes are checked on analysis."""
        if active_project is None or speech_job_picker.value is None:
            lipsync_unit_picker.options = []
            lipsync_unit_picker.value = None
            analyze_lipsync_button.disabled = True
            lipsync_status.value = "<span>No completed speech clip is selected.</span>"
            set_rig_mapping_status("Select a completed speech clip to edit its character mapping.")
            update_scene_render_buttons()
            return
        try:
            service = get_speech_job_service()
            references = service.list_completed_audio_units(
                active_project.id, speech_job_picker.value
            )
            plan = service.store.load_plan(active_project.id, speech_job_picker.value)
            names = plan.character_names
            options = [
                (
                    f"Line {reference.unit.line_number} · segment "
                    f"{reference.unit.segment_number} · "
                    f"{names.get(str(reference.unit.character_id), 'Character')} · "
                    f"{reference.checkpoint.duration_seconds or 0:.2f}s",
                    reference.unit.unit_id,
                )
                for reference in references
            ]
            valid_ids = [value for _, value in options]
            previous = str(lipsync_unit_picker.value) if lipsync_unit_picker.value else None
            lipsync_unit_picker.options = options
            chosen = selected_unit_id if selected_unit_id in valid_ids else previous
            if chosen not in valid_ids:
                chosen = valid_ids[0] if valid_ids else None
            lipsync_unit_picker.value = chosen
            analyze_lipsync_button.disabled = chosen is None
            if chosen is None:
                lipsync_status.value = (
                    "<span>No completed speech clip is available in this job.</span>"
                )
                set_rig_mapping_status(
                    "Rig mappings are configured per character after a clip completes."
                )
            else:
                try:
                    load_selected_rig_mapping()
                except StorageError as exc:
                    set_rig_mapping_status(str(exc), is_error=True)
        except StorageError as exc:
            lipsync_unit_picker.options = []
            lipsync_unit_picker.value = None
            analyze_lipsync_button.disabled = True
            set_lipsync_status(str(exc), is_error=True)
        update_scene_render_buttons()

    def selected_lipsync_character() -> tuple[Any, Any]:
        if (
            active_project is None
            or speech_job_picker.value is None
            or lipsync_unit_picker.value is None
        ):
            raise LipSyncError("Select a completed speech clip first.")
        plan = get_speech_job_service().store.load_plan(active_project.id, speech_job_picker.value)
        unit = next(
            (item for item in plan.units if item.unit_id == lipsync_unit_picker.value), None
        )
        if unit is None:
            raise LipSyncError("Selected clip is not in the chosen speech job.")
        return characters.load(unit.character_id), unit

    def load_selected_rig_mapping() -> None:
        character, _ = selected_lipsync_character()
        mapping = get_lipsync_service().load_mapping(character.id)
        if mapping is None:
            rig_mode_picker.value = "static"
            morph_targets_editor.value = "{}"
            jaw_target_editor.value = ""
            jaw_weights_editor.value = json.dumps(DEFAULT_JAW_OPEN_BY_SHAPE, indent=2)
            set_rig_mapping_status(
                f"No mapping saved for {character.name}; analysis will use static fallback "
                "until you save a mapping."
            )
            return
        rig_mode_picker.value = mapping.mode
        morph_targets_editor.value = json.dumps(mapping.morph_targets, indent=2, ensure_ascii=False)
        jaw_target_editor.value = mapping.jaw_target or ""
        jaw_weights_editor.value = json.dumps(
            mapping.jaw_open_by_shape, indent=2, ensure_ascii=False
        )
        set_rig_mapping_status(
            f"Loaded {mapping.mode} mapping for {character.name} "
            f"(asset {mapping.asset_sha256[:12]}…)."
        )

    def on_lipsync_unit_selection(change: dict[str, Any]) -> None:
        if change.get("name") != "value":
            return
        if lipsync_unit_picker.value is None:
            analyze_lipsync_button.disabled = True
            update_scene_render_buttons()
            return
        analyze_lipsync_button.disabled = False
        update_scene_render_buttons()
        try:
            load_selected_rig_mapping()
        except StorageError as exc:
            set_rig_mapping_status(str(exc), is_error=True)

    def on_load_rig_mapping(_: widgets.Button) -> None:
        try:
            load_selected_rig_mapping()
        except StorageError as exc:
            set_rig_mapping_status(str(exc), is_error=True)

    def on_save_rig_mapping(_: widgets.Button) -> None:
        try:
            character, _ = selected_lipsync_character()
            mode = rig_mode_picker.value
            if mode == "morph_targets":
                morph_targets = parse_json_object(
                    morph_targets_editor.value, label="Morph-target mapping"
                )
                mapping = RigMapping(
                    character_id=character.id,
                    asset_sha256=character.asset_sha256,
                    mode=mode,
                    morph_targets=morph_targets,
                )
            elif mode == "jaw":
                jaw_weights = parse_json_object(jaw_weights_editor.value, label="Jaw weights")
                mapping = RigMapping(
                    character_id=character.id,
                    asset_sha256=character.asset_sha256,
                    mode=mode,
                    jaw_target=jaw_target_editor.value,
                    jaw_open_by_shape=jaw_weights,
                )
            else:
                mapping = RigMapping(
                    character_id=character.id,
                    asset_sha256=character.asset_sha256,
                    mode="static",
                )
            saved = get_lipsync_service().save_mapping(mapping)
            set_rig_mapping_status(
                f"Saved {saved.mode} mapping for {character.name} "
                f"(asset {saved.asset_sha256[:12]}…). Target names are not auto-verified."
            )
        except ValidationError as exc:
            set_rig_mapping_status(f"Invalid rig mapping: {exc}", is_error=True)
        except StorageError as exc:
            set_rig_mapping_status(str(exc), is_error=True)

    def on_analyze_lipsync(_: widgets.Button) -> None:
        nonlocal lip_sync_worker
        try:
            if active_project is None or speech_job_picker.value is None:
                raise LipSyncError("Open a project and select a speech job first.")
            if lipsync_unit_picker.value is None:
                raise LipSyncError("Select a completed clip first.")
            if speech_job_worker is not None and speech_job_worker.is_alive():
                raise LipSyncError(
                    "Wait for the speech job to stop before starting lip-sync analysis."
                )
            if lip_sync_worker is not None and lip_sync_worker.is_alive():
                raise LipSyncError("A lip-sync analysis is already running in this notebook.")
            use_hint = lipsync_dialog_hint.value
            if use_hint and lipsync_recognizer.value != "pocketSphinx":
                raise LipSyncError(
                    "The transcript hint is enabled only for PocketSphinx; do not assume it "
                    "improves Hindi/Hinglish phonetic recognition."
                )
            project_id = str(active_project.id)
            job_id = str(speech_job_picker.value)
            unit_id = str(lipsync_unit_picker.value)
            executable = lipsync_executable.value.strip()
            recognizer = lipsync_recognizer.value
            service = get_lipsync_service()
            analyze_lipsync_button.disabled = True
            set_lipsync_status("Running Rhubarb locally on the selected completed WAV…")

            def worker() -> None:
                nonlocal lip_sync_worker
                try:
                    artifact = service.analyze_unit(
                        project_id,
                        job_id,
                        unit_id,
                        executable=executable,
                        recognizer=recognizer,
                        use_dialog_hint=use_hint,
                    )
                    doc = artifact.document
                    set_lipsync_status(
                        f"Saved {len(doc.cues):,} cue(s) for {doc.character_name}; "
                        f"{doc.static_fallback_cues:,} cue(s) use static fallback. "
                        f"Recognizer: {doc.recognizer}. Review timing and rig names before use."
                    )
                    with lipsync_output:
                        clear_output(wait=True)
                        display(FileLink(str(artifact.path)))
                except StorageError as exc:
                    set_lipsync_status(str(exc), is_error=True)
                except Exception:
                    set_lipsync_status(
                        "Lip-sync worker stopped unexpectedly. Check the runtime log and "
                        "refresh the selected speech job.",
                        is_error=True,
                    )
                finally:
                    lip_sync_worker = None
                    analyze_lipsync_button.disabled = lipsync_unit_picker.value is None

            lip_sync_worker = threading.Thread(
                target=worker,
                name=f"lipsync-{unit_id.replace(':', '-')}",
                daemon=True,
            )
            lip_sync_worker.start()
        except ValidationError as exc:
            set_lipsync_status(f"Invalid rig mapping: {exc}", is_error=True)
        except StorageError as exc:
            set_lipsync_status(str(exc), is_error=True)

    def on_speech_job_selection(change: dict[str, Any]) -> None:
        if change.get("name") != "value" or active_project is None:
            return
        if speech_job_picker.value is None:
            update_speech_job_buttons()
            refresh_lipsync_units()
            return
        try:
            job = get_speech_job_service().get(active_project.id, speech_job_picker.value)
            render_speech_job(job)
        except StorageError as exc:
            set_speech_job_status(str(exc), is_error=True)
        update_speech_job_buttons()
        refresh_lipsync_units()

    def on_scene_render_job_selection(change: dict[str, Any]) -> None:
        if change.get("name") != "value" or active_project is None:
            return
        update_scene_render_buttons()
        if scene_render_job_picker.value is not None:
            refresh_scene_render_jobs(str(scene_render_job_picker.value))

    def on_create_scene_render(_: widgets.Button) -> None:
        try:
            if active_project is None or speech_job_picker.value is None:
                raise RenderJobError("Open a project and select a completed speech job first.")
            if lipsync_unit_picker.value is None:
                raise RenderJobError(
                    "Select one completed speech clip above before staging a scene."
                )
            if not scene_trust_acknowledgement.value:
                raise RenderJobError(
                    "Confirm asset rights and trust the GLB and Blender binary before queueing."
                )
            if speech_job_worker is not None and speech_job_worker.is_alive():
                raise RenderJobError("Wait for speech generation to stop before rendering.")
            if lip_sync_worker is not None and lip_sync_worker.is_alive():
                raise RenderJobError("Wait for lip-sync analysis to stop before rendering.")
            if scene_render_worker is not None and scene_render_worker.is_alive():
                raise RenderJobError("A scene-render chunk is already running in this notebook.")
            options = RenderOptions(
                duration_seconds=float(scene_duration.value),
                fps=int(scene_fps_picker.value),
                resolution=scene_resolution_picker.value,
                chunk_frames=12,
                camera_preset=scene_camera_picker.value,
                background_color=scene_background_color.value.strip(),
                device=scene_device_picker.value,
                motion="gentle_idle",
            )
            job = get_scene_render_service().create(
                active_project.id,
                speech_job_picker.value,
                lipsync_unit_picker.value,
                options=options,
                use_lipsync=scene_use_lipsync.value,
                trusted_asset_acknowledged=True,
            )
            refresh_scene_render_jobs(str(job.id))
            plan = get_scene_render_service().store.load_plan(active_project.id, job.id)
            duration_note = f"{plan.rendered_duration_seconds:.2f}s / {plan.frame_count} frame(s)"
            cue_note = (
                "saved lip-sync cues snapshotted"
                if plan.lip_sync_document
                else "static mouth fallback"
            )
            set_scene_render_status(
                f"Queued {duration_note}; {job.total_chunks} checkpointed chunk(s); {cue_note}. "
                "Preflight runs before the GLB is copied into Blender."
            )
        except (ValidationError, StorageError) as exc:
            set_scene_render_status(str(exc), is_error=True)

    def on_run_next_render_chunk(_: widgets.Button) -> None:
        nonlocal scene_render_worker
        try:
            if not scene_trust_acknowledgement.value:
                raise RenderJobError(
                    "Confirm again that you trust this GLB and Blender executable before rendering."
                )
            if active_project is None or scene_render_job_picker.value is None:
                raise RenderJobError("Create or select a scene-render job first.")
            if scene_render_worker is not None and scene_render_worker.is_alive():
                raise RenderJobError("A Blender render chunk is already running in this notebook.")
            if speech_job_worker is not None and speech_job_worker.is_alive():
                raise RenderJobError("Wait for the speech worker to finish before rendering.")
            if lip_sync_worker is not None and lip_sync_worker.is_alive():
                raise RenderJobError("Wait for lip-sync analysis to finish before rendering.")
            project_id = str(active_project.id)
            render_id = str(scene_render_job_picker.value)
            executable = blender_executable.value.strip()
            service = get_scene_render_service()
            render_next_chunk_button.disabled = True
            create_scene_render_button.disabled = True
            scene_render_job_picker.disabled = True
            speech_job_picker.disabled = True
            lipsync_unit_picker.disabled = True
            project_picker.disabled = True
            create_button.disabled = True
            open_button.disabled = True
            refresh_projects.disabled = True
            set_scene_render_status(
                "Starting a bounded Blender 5.3.x preflight/render worker; no video is being muxed…"
            )

            def worker() -> None:
                nonlocal scene_render_worker
                try:
                    outcome = service.run_next_chunk(
                        project_id,
                        render_id,
                        executable=executable,
                        trusted_asset_acknowledged=True,
                    )
                    render_scene_job(
                        outcome.job,
                        message=(
                            f"Rendered frames {outcome.checkpoint.frame_start}–"
                            f"{outcome.checkpoint.frame_end} ({outcome.checkpoint.device_used})."
                        ),
                    )
                    with scene_render_output:
                        clear_output(wait=True)
                        if outcome.frame_paths:
                            display(FileLink(str(outcome.frame_paths[-1])))
                            print(
                                f"Last frame of chunk {outcome.checkpoint.chunk_index + 1}; "
                                f"{len(outcome.frame_paths)} PNG(s) checkpointed."
                            )
                        if outcome.checkpoint.gpu_fallback:
                            print(
                                "GPU render failed or was unavailable; this chunk used CPU fallback."
                            )
                        if outcome.job.status != "completed":
                            print("Click ‘Preflight / render next chunk’ again to continue.")
                except StorageError as exc:
                    set_scene_render_status(str(exc), is_error=True)
                except Exception:
                    set_scene_render_status(
                        "Blender worker stopped unexpectedly. Refresh render jobs to inspect the "
                        "last durable chunk checkpoint.",
                        is_error=True,
                    )
                finally:
                    scene_render_worker = None
                    scene_render_job_picker.disabled = False
                    speech_job_picker.disabled = False
                    lipsync_unit_picker.disabled = False
                    project_picker.disabled = False
                    create_button.disabled = False
                    open_button.disabled = False
                    refresh_projects.disabled = False
                    refresh_scene_render_jobs(render_id)

            scene_render_worker = threading.Thread(
                target=worker,
                name=f"scene-render-{render_id[:8]}",
                daemon=True,
            )
            scene_render_worker.start()
        except StorageError as exc:
            set_scene_render_status(str(exc), is_error=True)

    def on_refresh_scene_renders(_: widgets.Button) -> None:
        refresh_scene_render_jobs()

    def on_create_video_export(_: widgets.Button) -> None:
        try:
            if active_project is None or scene_render_job_picker.value is None:
                raise VideoExportError("Select a completed scene-render job in Phase 7 first.")
            if not export_rights_acknowledgement.value:
                raise VideoExportError(
                    "Review the asset/music rights and speech-output caveat, then acknowledge before export."
                )
            if video_export_worker is not None and video_export_worker.is_alive():
                raise VideoExportError("Wait for the current MP4 export to finish first.")
            if scene_render_worker is not None and scene_render_worker.is_alive():
                raise VideoExportError("Wait for the Blender render worker to finish first.")
            if speech_job_worker is not None and speech_job_worker.is_alive():
                raise VideoExportError("Wait for speech generation to finish before exporting.")
            music_upload = _optional_uploaded_wav(export_music_upload.value)
            music_name, music_bytes = music_upload if music_upload else (None, None)
            job = get_video_export_service().create(
                active_project.id,
                scene_render_job_picker.value,
                options=VideoExportOptions(
                    video_codec=export_video_codec.value,
                    music_gain=float(export_music_gain.value),
                ),
                music_filename=music_name,
                music_wav_bytes=music_bytes,
                rights_acknowledged=True,
            )
            service = get_video_export_service()
            duration = service.store.load_plan(active_project.id, job.id).rendered_duration_seconds
            refresh_video_export_jobs(str(job.id))
            music_note = (
                "with optional music snapshot" if music_bytes is not None else "dialogue only"
            )
            set_video_export_status(
                f"Queued {duration:.2f}s MP4 export, {music_note}. "
                "FFmpeg preflight runs before staging the inputs."
            )
        except (ValidationError, StorageError) as exc:
            set_video_export_status(str(exc), is_error=True)

    def on_run_video_export(_: widgets.Button) -> None:
        nonlocal video_export_worker
        try:
            if not export_rights_acknowledgement.value:
                raise VideoExportError(
                    "Confirm input rights and trust the selected FFmpeg/ffprobe executables before running."
                )
            if active_project is None or export_job_picker.value is None:
                raise VideoExportError("Queue or select an MP4 export first.")
            if video_export_worker is not None and video_export_worker.is_alive():
                raise VideoExportError("An MP4 export is already running in this notebook.")
            if speech_job_worker is not None and speech_job_worker.is_alive():
                raise VideoExportError("Wait for speech generation to finish before exporting.")
            if scene_render_worker is not None and scene_render_worker.is_alive():
                raise VideoExportError(
                    "Wait for the Blender render worker to finish before exporting."
                )
            if lip_sync_worker is not None and lip_sync_worker.is_alive():
                raise VideoExportError("Wait for lip-sync analysis to finish before exporting.")
            project_id = str(active_project.id)
            export_id = str(export_job_picker.value)
            ffmpeg_path = ffmpeg_executable.value.strip()
            ffprobe_path = ffprobe_executable.value.strip() or None
            service = get_video_export_service()
            queue_video_export_button.disabled = True
            refresh_video_exports_button.disabled = True
            run_video_export_button.disabled = True
            export_job_picker.disabled = True
            set_video_export_status(
                "Running bounded FFmpeg/ffprobe preflight, then staging verified inputs…"
            )

            def worker() -> None:
                nonlocal video_export_worker
                try:
                    outcome: VideoExportOutcome = service.run(
                        project_id,
                        export_id,
                        ffmpeg_executable=ffmpeg_path,
                        ffprobe_executable=ffprobe_path,
                        trusted_tools_acknowledged=True,
                    )
                    render_video_export_job(outcome.job, message="Final MP4 verified.")
                    display_verified_video(outcome.path)
                except StorageError as exc:
                    set_video_export_status(str(exc), is_error=True)
                except Exception:
                    set_video_export_status(
                        "FFmpeg export stopped unexpectedly. Refresh exports to inspect the saved job state.",
                        is_error=True,
                    )
                finally:
                    video_export_worker = None
                    queue_video_export_button.disabled = False
                    refresh_video_exports_button.disabled = False
                    export_job_picker.disabled = False
                    refresh_video_export_jobs(export_id)

            video_export_worker = threading.Thread(
                target=worker,
                name=f"video-export-{export_id[:8]}",
                daemon=True,
            )
            video_export_worker.start()
        except StorageError as exc:
            set_video_export_status(str(exc), is_error=True)

    def on_refresh_video_exports(_: widgets.Button) -> None:
        refresh_video_export_jobs()

    def on_video_export_job_selection(change: dict[str, Any]) -> None:
        if change.get("name") != "value" or active_project is None:
            return
        refresh_video_export_jobs(str(export_job_picker.value) if export_job_picker.value else None)

    def selected_candidate() -> VoiceCandidate:
        candidates = refresh_voice_candidates()
        index = voice_candidate_picker.value
        if not candidates or index is None or index not in range(len(candidates)):
            raise TTSError("Choose a valid voice variant first.")
        return candidates[index]

    def on_create(_: widgets.Button) -> None:
        try:
            project = projects.create(project_name.value)
            activate_project(project)
            set_status(f"Created and opened project: {project.name}")
        except StorageError as exc:
            set_status(str(exc), is_error=True)

    def on_open(_: widgets.Button) -> None:
        try:
            if project_picker.value is None:
                raise StorageError("Create a project or select one to open.")
            activate_project(projects.load(project_picker.value))
            set_status(f"Opened project: {active_project.name if active_project else ''}")
        except StorageError as exc:
            set_status(str(exc), is_error=True)

    def on_refresh(_: widgets.Button) -> None:
        try:
            selected = str(active_project.id) if active_project else None
            refresh_project_options(selected)
            if active_project:
                activate_project(projects.load(active_project.id))
            set_status("Project and character lists refreshed.")
        except StorageError as exc:
            set_status(str(exc), is_error=True)

    def on_attach(_: widgets.Button) -> None:
        try:
            if active_project is None:
                raise StorageError("Open a project first.")
            if library_picker.value is None:
                raise CharacterError("The shared character library is empty.")
            activate_project(characters.attach(active_project.id, library_picker.value))
            set_status("Character added to the project.")
        except StorageError as exc:
            set_status(str(exc), is_error=True)

    def on_detach(_: widgets.Button) -> None:
        try:
            if active_project is None:
                raise StorageError("Open a project first.")
            if attached_picker.value is None:
                raise CharacterError("Select a project character first.")
            activate_project(characters.detach(active_project.id, attached_picker.value))
            set_status("Character removed from this project; the shared library asset is retained.")
        except StorageError as exc:
            set_status(str(exc), is_error=True)

    def on_import(_: widgets.Button) -> None:
        nonlocal active_project
        try:
            if active_project is None:
                raise StorageError("Open a project before importing a character.")
            upload_name, content = _uploaded_payload(character_file.value)
            display_name = character_name.value.strip() or Path(upload_name).stem
            character = characters.add_character(
                name=display_name,
                description=character_description.value,
                upload_name=upload_name,
                content=content,
            )
            attached_message = ""
            if attach_after_upload.value:
                try:
                    updated_project = characters.attach(active_project.id, character.id)
                    activate_project(updated_project)
                    attached_message = " and added it to the open project"
                except StorageError as exc:
                    attached_message = f"; saved in the shared library but not attached: {exc}"
            refresh_character_options()
            set_status(f"Imported {character.name}{attached_message}.")
        except StorageError as exc:
            set_status(str(exc), is_error=True)

    def on_script_change(change: dict[str, Any]) -> None:
        nonlocal script_dirty
        if change.get("name") != "value" or script_loading or active_project is None:
            return
        project_id = str(active_project.id)
        script_dirty = script_editor.value != active_project.script
        if script_dirty:
            script_drafts[project_id] = script_editor.value
            set_script_status("Draft changed; validate it before saving.")
        else:
            script_drafts.pop(project_id, None)
            set_script_status(
                "Draft matches the saved source; validate before updating parsed lines."
            )
        script_preview.value = ""

    def on_validate_script(_: widgets.Button) -> None:
        try:
            if active_project is None:
                raise StorageError("Open a project before validating a script.")
            result = script_service.validate(active_project.id, script_editor.value)
            matches_saved_lines = (
                result.valid
                and script_editor.value == active_project.script
                and active_project.script_lines == list(result.lines)
            )
            render_script_validation(result, saved=matches_saved_lines)
        except StorageError as exc:
            set_script_status(str(exc), is_error=True)

    def on_save_script(_: widgets.Button) -> None:
        nonlocal active_project, script_dirty
        try:
            if active_project is None:
                raise StorageError("Open a project before saving a script.")
            updated_project, result = script_service.save(active_project.id, script_editor.value)
            active_project = updated_project
            script_drafts.pop(str(updated_project.id), None)
            script_dirty = False
            refresh_character_options()
            render_script_validation(result, saved=True)
            set_status("Validated script and parsed lines saved to the project.")
        except ScriptValidationError as exc:
            render_script_validation(exc.result)
            set_script_status("Script was not saved; fix the issues shown below.", is_error=True)
        except StorageError as exc:
            set_script_status(str(exc), is_error=True)

    def on_queue_speech_job(_: widgets.Button) -> None:
        try:
            if active_project is None:
                raise SpeechJobError("Open a project before queueing speech.")
            if script_dirty:
                raise SpeechJobError("Save the current script before queueing a speech job.")
            job = get_speech_job_service().create(active_project.id)
            refresh_speech_job_options(str(job.id))
            set_speech_job_status(
                f"Queued {job.total_units:,} speech clip(s). Start it when ready; saved voices "
                "are snapshotted in this job."
            )
        except StorageError as exc:
            set_speech_job_status(str(exc), is_error=True)

    def start_speech_job(mode: str) -> None:
        nonlocal speech_job_worker, active_speech_job
        try:
            if not rights_acknowledgement.value:
                raise SpeechJobError(
                    "Review the gated-model and unresolved output-rights notice, then acknowledge it."
                )
            if active_project is None:
                raise SpeechJobError("Open a project before starting a speech job.")
            if speech_job_worker is not None and speech_job_worker.is_alive():
                raise SpeechJobError("A speech job is already running in this notebook.")
            if speech_job_picker.value is None:
                raise SpeechJobError("Queue or select a speech job first.")
            project_id = str(active_project.id)
            job_id = str(speech_job_picker.value)
            job = get_speech_job_service().get(project_id, job_id)
            if mode == "start" and job.status != "pending":
                raise SpeechJobError(
                    "Choose a pending, cancelled, or interrupted job to start/resume."
                )
            if mode == "resume" and job.status not in {"cancelled", "interrupted", "pending"}:
                raise SpeechJobError("Only a cancelled or interrupted job can be resumed.")
            if mode == "retry" and job.status != "failed":
                raise SpeechJobError("Choose a failed job to retry.")

            service = get_speech_job_service()
            active_speech_job = (project_id, job_id)
            speech_job_progress.value = 0
            speech_job_progress.max = max(job.total_units, 1)
            speech_job_progress.value = min(job.completed_units, speech_job_progress.max)
            run_speech_job_button.disabled = True
            retry_speech_job_button.disabled = True
            cancel_speech_job_button.disabled = False
            speech_job_picker.disabled = True
            queue_speech_job_button.disabled = True
            refresh_speech_jobs_button.disabled = True
            audition_button.disabled = True
            save_voice_button.disabled = True
            project_picker.disabled = True
            create_button.disabled = True
            open_button.disabled = True
            set_speech_job_status("Starting the saved speech job in a background notebook worker…")

            def report_progress(updated_job: Job) -> None:
                render_speech_job(updated_job)

            def worker() -> None:
                nonlocal speech_job_worker, active_speech_job
                try:
                    if mode == "start":
                        result = service.run(project_id, job_id, progress=report_progress)
                    elif mode == "resume":
                        result = service.resume(project_id, job_id, progress=report_progress)
                    else:
                        result = service.retry(project_id, job_id, progress=report_progress)
                    render_speech_job(result)
                except StorageError as exc:
                    set_speech_job_status(str(exc), is_error=True)
                except Exception:
                    set_speech_job_status(
                        "Speech worker stopped unexpectedly. Refresh jobs to check or recover "
                        "the persisted checkpoint.",
                        is_error=True,
                    )
                finally:
                    active_speech_job = None
                    speech_job_worker = None
                    project_picker.disabled = False
                    create_button.disabled = False
                    open_button.disabled = False
                    speech_job_picker.disabled = False
                    queue_speech_job_button.disabled = False
                    refresh_speech_jobs_button.disabled = False
                    audition_button.disabled = False
                    save_voice_button.disabled = False
                    try:
                        refresh_speech_job_options(job_id)
                    except Exception:
                        set_speech_job_status(
                            "The worker ended; refresh jobs to reload persisted progress."
                        )

            speech_job_worker = threading.Thread(
                target=worker,
                name=f"speech-job-{job_id[:8]}",
                daemon=True,
            )
            speech_job_worker.start()
        except StorageError as exc:
            set_speech_job_status(str(exc), is_error=True)

    def on_run_speech_job(_: widgets.Button) -> None:
        if active_project is None or speech_job_picker.value is None:
            set_speech_job_status("Open a project and select a speech job first.", is_error=True)
            return
        try:
            job = get_speech_job_service().get(active_project.id, speech_job_picker.value)
            mode = "start" if job.status == "pending" else "resume"
            start_speech_job(mode)
        except StorageError as exc:
            set_speech_job_status(str(exc), is_error=True)

    def on_retry_speech_job(_: widgets.Button) -> None:
        start_speech_job("retry")

    def on_cancel_speech_job(_: widgets.Button) -> None:
        try:
            if active_speech_job is not None:
                project_id, job_id = active_speech_job
            elif active_project is not None and speech_job_picker.value is not None:
                project_id, job_id = str(active_project.id), str(speech_job_picker.value)
            else:
                raise SpeechJobError("Select a speech job to cancel.")
            job = get_speech_job_service().cancel(project_id, job_id)
            if job.status == "running":
                set_speech_job_status(
                    "Cancellation requested; the current TTS clip will finish before stopping."
                )
            else:
                render_speech_job(job)
            update_speech_job_buttons()
        except StorageError as exc:
            set_speech_job_status(str(exc), is_error=True)

    def on_refresh_speech_jobs(_: widgets.Button) -> None:
        refresh_speech_job_options()

    def on_audition(_: widgets.Button) -> None:
        nonlocal last_audition
        try:
            if not rights_acknowledgement.value:
                raise TTSError(
                    "Review the model gate and unresolved output-rights notice, then acknowledge it."
                )
            if voice_character_picker.value is None:
                raise TTSError("Attach a character to this project before setting its voice.")
            candidate = selected_candidate()
            profile = candidate.profile
            text = voice_sample.value.strip()
            artifact = get_tts_service().synthesize(voice_character_picker.value, text, profile)
            last_audition = (str(voice_character_picker.value), profile, text)
            with voice_audio:
                clear_output(wait=True)
                display(Audio(filename=str(artifact.path), autoplay=False))
            cache_note = (
                "reused cached clip" if artifact.cache_hit else "saved audition to Drive cache"
            )
            set_voice_status(
                f"Audition ready: {profile.speaker_name}, {artifact.duration_seconds:.1f}s, "
                f"{artifact.sample_rate} Hz ({cache_note})."
            )
        except StorageError as exc:
            last_audition = None
            set_voice_status(str(exc), is_error=True)

    def on_save_voice(_: widgets.Button) -> None:
        try:
            if not rights_acknowledgement.value:
                raise TTSError(
                    "Review the model gate and unresolved output-rights notice, then acknowledge it."
                )
            if voice_character_picker.value is None:
                raise TTSError("Select a project character first.")
            candidate = selected_candidate()
            profile = candidate.profile
            text = voice_sample.value.strip()
            if last_audition != (str(voice_character_picker.value), profile, text):
                raise TTSError("Audition the currently selected voice and sample before saving it.")
            get_tts_service().save_voice(voice_character_picker.value, profile)
            update_saved_voice_status()
            set_voice_status(
                f"Saved {profile.speaker_name} (seed {profile.seed}) as the character's voice."
            )
        except StorageError as exc:
            set_voice_status(str(exc), is_error=True)

    def on_voice_language_change(change: dict[str, Any]) -> None:
        nonlocal last_audition
        if change.get("name") != "value":
            return
        old_defaults = set(DEFAULT_AUDITION_TEXT.values())
        if voice_sample.value in old_defaults:
            voice_sample.value = DEFAULT_AUDITION_TEXT[voice_language.value]
        last_audition = None
        refresh_voice_candidates()
        with voice_audio:
            clear_output(wait=True)
        set_voice_status("Choose a variant and audition it before saving.")

    def on_voice_seed_change(change: dict[str, Any]) -> None:
        nonlocal last_audition
        if change.get("name") != "value":
            return
        last_audition = None
        refresh_voice_candidates()
        with voice_audio:
            clear_output(wait=True)

    def on_voice_candidate_change(change: dict[str, Any]) -> None:
        nonlocal last_audition
        if change.get("name") != "value":
            return
        last_audition = None
        with voice_audio:
            clear_output(wait=True)

    def on_voice_sample_change(change: dict[str, Any]) -> None:
        nonlocal last_audition
        if change.get("name") != "value" or change.get("old") == change.get("new"):
            return
        last_audition = None
        with voice_audio:
            clear_output(wait=True)
        set_voice_status("Sample changed; audition the current text before saving.")

    def on_voice_character_change(change: dict[str, Any]) -> None:
        nonlocal last_audition
        if change.get("name") != "value":
            return
        last_audition = None
        with voice_audio:
            clear_output(wait=True)
        update_saved_voice_status()
        if voice_character_picker.value is not None:
            set_voice_status("Character changed; audition the current selection before saving.")

    create_button.on_click(on_create)
    open_button.on_click(on_open)
    refresh_projects.on_click(on_refresh)
    attach_button.on_click(on_attach)
    detach_button.on_click(on_detach)
    upload_button.on_click(on_import)
    audition_button.on_click(on_audition)
    save_voice_button.on_click(on_save_voice)
    validate_script_button.on_click(on_validate_script)
    save_script_button.on_click(on_save_script)
    queue_speech_job_button.on_click(on_queue_speech_job)
    refresh_speech_jobs_button.on_click(on_refresh_speech_jobs)
    run_speech_job_button.on_click(on_run_speech_job)
    retry_speech_job_button.on_click(on_retry_speech_job)
    cancel_speech_job_button.on_click(on_cancel_speech_job)
    load_rig_mapping_button.on_click(on_load_rig_mapping)
    save_rig_mapping_button.on_click(on_save_rig_mapping)
    analyze_lipsync_button.on_click(on_analyze_lipsync)
    create_scene_render_button.on_click(on_create_scene_render)
    refresh_scene_renders_button.on_click(on_refresh_scene_renders)
    render_next_chunk_button.on_click(on_run_next_render_chunk)
    queue_video_export_button.on_click(on_create_video_export)
    refresh_video_exports_button.on_click(on_refresh_video_exports)
    run_video_export_button.on_click(on_run_video_export)
    export_job_picker.observe(on_video_export_job_selection, names="value")
    speech_job_picker.observe(on_speech_job_selection, names="value")
    lipsync_unit_picker.observe(on_lipsync_unit_selection, names="value")
    scene_render_job_picker.observe(on_scene_render_job_selection, names="value")
    script_editor.observe(on_script_change, names="value")
    voice_language.observe(on_voice_language_change, names="value")
    voice_seed.observe(on_voice_seed_change, names="value")
    voice_candidate_picker.observe(on_voice_candidate_change, names="value")
    voice_sample.observe(on_voice_sample_change, names="value")
    voice_character_picker.observe(on_voice_character_change, names="value")
    refresh_voice_candidates()

    try:
        refresh_project_options()
    except StorageError as exc:
        set_status(str(exc), is_error=True)

    display(
        widgets.VBox(
            [
                widgets.HTML("<h3>AI Cartoon Studio — Phase 8: Bounded MP4 Export Prototype</h3>"),
                widgets.HTML(
                    "Create projects, attach user-owned characters, save validated dialogue and "
                    "per-character voices, generate resumable speech clips, analyze optional Rhubarb "
                    "cues, render a guarded one-character Blender image sequence, and build a "
                    "hash-verified short MP4 from one completed render job. FFmpeg is a separately "
                    "installed trusted executable; this remains a prototype, not a production service."
                ),
                project_name,
                create_button,
                widgets.HBox([project_picker, open_button, refresh_projects]),
                project_panel,
                status,
            ]
        )
    )
