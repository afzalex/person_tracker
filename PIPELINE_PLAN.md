# Scene-Aware Person Tracking and Reframing Pipeline Plan

## 1. Objective

Build a reproducible and resumable pipeline that can:

- Detect and review scenes in a source video.
- Process the whole video as one scene or multiple selected scenes.
- Detect, track and identify people without repeating expensive inference unnecessarily.
- Share face evidence across scenes when requested.
- Let the user select and manually correct the target person.
- Render every scene independently with correction-aware framing.
- Combine enabled rendered scenes into one final video.
- Use low-resolution analysis proxies for large videos while retaining the original source for high-quality face crops and final rendering.
- Run interactively from standalone notebooks or headlessly from a master workflow.

Notebooks should remain thin interactive controllers. Reusable processing, storage, validation and rendering logic should live in Python modules.

---

## 2. Target Pipeline

~~~text
00 Scene Detection and Review
            ↓
Enabled scene manifest
            ↓
01 Collect Tracking and Face Observations
            ↓
Optional Combined Face Gallery
            ↓
02 Resolve Logical Identities
            ↓
03 Analyze Tracks and Select the Target
            ↓
03A Review and Save Manual Corrections
            ↓
04A Build Corrected Framing and Render Each Scene
            ↓
05 Combine Rendered Scenes
~~~

Notebook 04 remains available as an automatic baseline renderer that ignores manual corrections. Notebook 04A is the preferred renderer after notebook 03A has been used.

---

## 3. Notebook Inputs

Every notebook receives one input bundle:

~~~python
NotebookInputs(
    shared=SharedConfig(...),
    stage=StageConfig(...),
    context=PipelineContext(...),
)
~~~

### 3.1 Shared configuration

Shared configuration contains settings that affect multiple stages:

~~~python
SharedConfig(
    source_video=...,
    mode="ANALYSIS",
    scene_mode="MULTI",
    gallery_mode="COMBINED",
    reuse_policy="compatible",
    analysis_source="proxy",
    face_source="original",
    render_source="original",
    output_root=...,
)
~~~

Likely shared fields:

- Source video.
- Analysis or production mode.
- Single-scene or multi-scene mode.
- Combined or per-scene face gallery mode.
- Reuse policy.
- Processing time or frame restrictions.
- Analysis proxy policy.
- Output and run roots.
- Configuration schema version.

### 3.2 Stage-specific configuration

Each stage owns a typed configuration class:

~~~text
SceneDetectionConfig
ObservationConfig
IdentityConfig
AnalysisConfig
CorrectionConfig
RenderConfig
CombineConfig
~~~

Examples:

~~~python
ObservationConfig(
    detector_model="yolo11m.pt",
    tracker_config="subject_deepocsort.yaml",
    detection_confidence=0.35,
    tracking_width=1280,
    face_scan_stride=3,
    face_crop_source="original",
)
~~~

~~~python
RenderConfig(
    output_size=(1080, 1920),
    response_time=0.35,
    encoder_preset="p6",
    encoder_quality=18,
    use_open_corrections=True,
)
~~~

A stage configuration must not redefine shared fields such as the source video, Run ID, scene mode or gallery mode.

### 3.3 Runtime context

Runtime state is not configuration. It belongs in a separate context:

~~~python
PipelineContext(
    run_id="video-run-001",
    scene_id="scene-000012",
    run_directory=...,
    stage="observation",
    upstream_artifacts=...,
)
~~~

The context contains:

- Run ID.
- Active scene ID.
- Run and scene directories.
- Current stage.
- Parent run or cloned configuration source.
- Paths to compatible upstream artifacts.
- Source, configuration and artifact fingerprints.

---

## 4. Configuration Resolution

Configuration can come from four sources:

1. Built-in defaults.
2. Previously saved configuration.
3. Current notebook configuration.
4. Parent or master overrides.

Precedence:

~~~text
defaults < saved < current notebook < parent/master
~~~

Consequences:

- A standalone notebook can modify saved settings through its configuration cell.
- When a notebook is invoked by the master, parent values remain authoritative.
- The same resolution code is used in standalone and parent-controlled execution.

Environment variables should identify where to load configuration and context:

~~~text
PERSON_TRACKER_CONFIG=/path/to/config.json
PERSON_TRACKER_RUN_ID=video-run-001
PERSON_TRACKER_SCENE_ID=scene-000012
~~~

Environment variables should not contain every individual model or rendering setting.

### 4.1 Configuration provenance

Every notebook should display the final resolved values and their sources:

~~~text
SOURCE_VIDEO       source04_fixed.mp4   [saved shared config]
SCAN_STRIDE        2                    [current notebook]
ENCODER_QUALITY    18                   [parent master]
SCENE_ID           scene-000012         [runtime context]
~~~

The complete resolved configuration and provenance should be saved so every result can be reproduced.

---

## 5. Run Management and Reuse

A top-level run represents one pipeline for one source video:

~~~text
runs/video-run-001/
~~~

The Run ID can be explicitly provided, loaded while resuming a run, or generated for a new run. The Run ID alone must never be enough to reuse stored data.

### 5.1 Reuse policy

~~~python
reuse_policy = "compatible"
~~~

Supported policies:

- **never**: recompute every requested stage.
- **compatible**: reuse only when all relevant inputs and hashes match.
- **required**: fail if a compatible saved result is unavailable.

Compatibility checks should include:

- Source-video fingerprint.
- Scene ID and source boundaries.
- Shared configuration hash.
- Stage configuration hash.
- Upstream artifact hash.
- Configuration and artifact schema versions.
- Completion status.

### 5.2 Resume versus clone

Resuming uses the same Run ID and may reuse compatible artifacts:

~~~python
resume_run("video-run-001")
~~~

Cloning copies configuration into a new run without automatically reusing or modifying the previous run:

~~~python
clone_config(
    from_run="video-run-001",
    new_run="video-run-002",
)
~~~

---

## 6. Scene Model

All stages always operate on scene records.

### 6.1 Single-scene mode

When scene detection is disabled, the selected video range becomes one synthetic scene:

~~~text
scene-000001
~~~

### 6.2 Multi-scene mode

Scene detection creates multiple records:

~~~text
scene-000001
scene-000002
scene-000003
~~~

This avoids separate single-scene and multi-scene implementations.

### 6.3 Scene record

~~~python
{
    "scene_id": "scene-000012",
    "scene_index": 12,
    "source_start_frame": 1200,
    "source_end_frame": 1540,
    "start_seconds": 40.0,
    "end_seconds": 51.33,
    "enabled": True,
}
~~~

Source-video frames are authoritative. Extracted clips may additionally use scene-local frame numbers, but both source and scene frame numbers must be stored. Nothing should interpolate across a scene boundary.

---

## 7. Scene Detection and Review

Notebook 00 is responsible for:

- Detecting scene boundaries.
- Creating a fast labelled review video.
- Showing start, middle and end thumbnails.
- Letting the user enable or disable scenes.
- Saving the accepted scene manifest.

Its primary output is:

~~~text
scenes.jsonl
~~~

The scene manifest belongs to the top-level run and becomes an input to every later stage.

---

## 8. Interactive Scene Selection

When a stage notebook runs standalone, it provides a scene-selection cell:

~~~text
Active Scene: scene-000012
Source Frames: 1,200–1,539
Observation Status: complete
Identity Status: complete
Correction Status: incomplete
~~~

Selecting a scene creates a fresh context:

~~~python
scene_context = context.for_scene("scene-000012")
~~~

Downstream cells use the scene context and must not reuse loose state from the previously selected scene.

When a notebook is invoked by the master, the scene is already present in its context and interactive selection can be skipped.

---

## 9. Stage Responsibilities

### 9.1 Notebook 01: observations

Per scene:

- Decode the source range or analysis proxy.
- Detect people.
- Track people.
- Extract selected high-resolution face crops.
- Generate face embeddings.
- Save portable observations.

Outputs:

~~~text
manifest.json
tracks.jsonl
face_samples.jsonl
face_embeddings.npy
~~~

### 9.2 Notebook 02: identities

Per scene:

- Load observations without rerunning detection.
- Cluster face embeddings.
- Detect tracker identity switches.
- Assign persistent logical Person IDs.
- Optionally use a combined cross-scene gallery.

Primary output:

~~~text
identities.jsonl
~~~

### 9.3 Notebook 03: analysis and target selection

- Compare trackers and logical people.
- Review visibility and identity switches.
- Select the logical target person.
- Save the target selection.

Output:

~~~text
selected_person.json
~~~

### 9.4 Notebook 03A: manual corrections

Per scene:

- Mark the person absent.
- Assign an existing tracker to the target.
- Ignore an incorrect tracker identity.
- Provide a manual target box.
- Save corrections without modifying original tracking or identity files.

Output:

~~~text
manual_corrections.jsonl
~~~

Every correction should include the Run ID, Scene ID, target Person ID, source frame range, optional scene-local range, correction type, and tracker ID or box when applicable.

### 9.5 Notebook 04: automatic baseline render

- Uses automatic identity results.
- Ignores manual corrections.
- Builds lookahead and reappearance transitions.
- Smooths the vertical camera crop.
- Creates diagnostic and final videos.

### 9.6 Notebook 04A: corrected render

Per scene:

- Load corrections from notebook 03A.
- Resolve the target on every frame.
- Build correction-aware lookahead and reappearance transitions.
- Reset crop smoothing at the scene boundary.
- Render diagnostic and final corrected videos.

Correction precedence:

~~~text
Person Absent
    ↓
Manual Box
    ↓
Use Tracker
    ↓
Automatic Identity after ignored trackers are removed
~~~

An explicitly assigned tracker is authoritative. If it is absent, the resolver should not silently choose a different automatically identified person.

### 9.7 Notebook 05: scene combiner

- Load corrected outputs for enabled scenes.
- Preserve accepted scene order.
- Verify resolution, frame rate and codec compatibility.
- Preserve or reconstruct audio correctly.
- Concatenate without re-encoding when possible.
- Optionally apply configured transitions.
- Save the final combined video and timeline manifest.

Camera smoothing never continues across scene cuts.

---

## 10. Cross-Scene Face Information

Two gallery modes are supported.

### 10.1 Per-scene gallery

~~~python
gallery_mode = "PER_SCENE"
~~~

Each scene resolves identities independently. This is simpler and uses less memory, but the same person may receive different logical IDs in different scenes.

### 10.2 Combined gallery

~~~python
gallery_mode = "COMBINED"
~~~

This requires two passes:

~~~text
Collect observations from all enabled scenes
                    ↓
Build the combined face gallery
                    ↓
Resolve identities separately in each scene
~~~

Tracker IDs remain scene-local, while logical Person IDs may be shared:

~~~text
scene-000001 Track 15 → Person 10
scene-000002 Track 83 → Person 10
~~~

---

## 11. Large and 4K Video Strategy

Processing full 4K frames through every stage is unnecessary. Use an analysis proxy for scene detection, tracking and review, while retaining the original source for face crops and final rendering.

### 11.1 Recommended source by stage

| Stage | Recommended source |
|---|---|
| Scene detection | 480p or 720p proxy |
| Person detection and tracking | 720p or 1080p proxy |
| Face extraction | Original 4K frames |
| Identity resolution | Saved embeddings; no video decoding |
| Interactive review and corrections | 720p or 1080p proxy |
| Diagnostic videos | Low-resolution proxy |
| Final 04A rendering | Original 4K source |

Recommended defaults:

~~~text
Scene detection: 640 pixels wide
Tracking:        1280 or 1920 pixels wide
Review UI:       960-pixel JPEG display
Face crops:      original 4K
Final render:    original 4K → requested output size
~~~

People who occupy very few pixels may require a 1080p tracking proxy or tiled detection.

### 11.2 Proxy requirements

The proxy must preserve:

- Frame rate.
- Frame count.
- Frame order.
- Duration.
- Aspect ratio.
- Timestamp relationship.

Do not drop frames when creating the analysis proxy.

For constant-frame-rate video, source and proxy frame numbers should match exactly. For variable-frame-rate video, normalize to a known constant frame rate or save an explicit timestamp mapping.

### 11.3 Coordinate mapping

Save the source and analysis dimensions:

~~~python
source_size = (3840, 2160)
analysis_size = (1920, 1080)
~~~

Aspect-preserving scaling:

~~~python
scale_x = source_width / analysis_width
scale_y = source_height / analysis_height

source_box = (
    analysis_x1 * scale_x,
    analysis_y1 * scale_y,
    analysis_x2 * scale_x,
    analysis_y2 * scale_y,
)
~~~

Prefer normalized boxes:

~~~python
normalized_box = (
    x1 / analysis_width,
    y1 / analysis_height,
    x2 / analysis_width,
    y2 / analysis_height,
)
~~~

If a proxy is cropped, padded, letterboxed or rotated, save the full transform rather than assuming simple scaling. The preferred proxy preserves the original aspect ratio without cropping or padding.

### 11.4 High-resolution face extraction

1. Detect and track on the proxy.
2. Map selected face or person regions to source coordinates.
3. Read only original 4K frames selected for face sampling.
4. Extract high-resolution crops.
5. Generate InsightFace embeddings from those crops.

This preserves face-recognition quality without tracking every full-resolution frame.

### 11.5 Final rendering

Notebook 04A should:

- Read the original source.
- Convert normalized or proxy boxes to original coordinates.
- Crop directly from the original frame.
- Resize only the crop to the requested output.
- Encode once with the configured hardware encoder.

This keeps final output high quality even when analysis used a smaller proxy.

---

## 12. Storage Layout

~~~text
runs/<run-id>/
├── manifest.json
├── shared-config.json
├── configuration-provenance.json
├── scenes.jsonl
├── proxy/
│   ├── analysis.mp4
│   └── proxy-manifest.json
├── gallery/
│   └── combined-face-gallery.*
├── scenes/
│   ├── scene-000001/
│   │   ├── scene.json
│   │   ├── observation-config.json
│   │   ├── identity-config.json
│   │   ├── correction-config.json
│   │   ├── render-config.json
│   │   ├── tracks.jsonl
│   │   ├── face_samples.jsonl
│   │   ├── face_embeddings.npy
│   │   ├── identities.jsonl
│   │   ├── selected_person.json
│   │   ├── manual_corrections.jsonl
│   │   └── final-corrected.mp4
│   └── scene-000002/
│       └── ...
└── combined/
    ├── combine-config.json
    ├── final-video.mp4
    └── timeline.json
~~~

Every stage manifest should include its completion status, resolved configuration, configuration hash and upstream fingerprints.

---

## 13. Notebook and Python Responsibilities

Notebooks handle:

- Editable configuration cells.
- Interactive controls.
- Scene and person selection.
- Visual inspection.
- Progress display.
- Calls into reusable stage functions.

Python modules handle:

- Typed configuration models.
- Configuration resolution and provenance.
- Serialization and schema validation.
- Run and scene contexts.
- Compatibility checks.
- Observation collection.
- Identity resolution.
- Manual correction application.
- Framing.
- Rendering.
- Scene combination.

This allows standalone notebooks and the headless master to use the same implementation.

---

## 14. Scene-Aware Master Workflow

~~~python
inputs = resolve_notebook_inputs(...)
context = create_or_resume_context(inputs)

scenes = load_enabled_scenes(context)

collect_observations_for_scenes(scenes)

gallery = build_gallery(
    scenes,
    mode=inputs.shared.gallery_mode,
)

for scene in scenes:
    scene_context = context.for_scene(scene.scene_id)
    resolve_identities(scene_context, gallery)
    load_or_select_target(scene_context)
    load_manual_corrections(scene_context)
    render_corrected_scene(scene_context)

combine_rendered_scenes(context, scenes)
~~~

In ANALYSIS mode, the user may stop between stages, inspect results and provide corrections.

In PRODUCTION mode, review-only cells are skipped and compatible stored artifacts are reused according to policy.

---

## 15. Incremental Project Migration

The target architecture must not be implemented in one large change. Each phase below should leave the existing project runnable, include focused validation, and end at a reviewable checkpoint.

Migration rules:

- Make additive changes before removing old behavior.
- Keep the existing notebooks runnable while their replacements are developed.
- Migrate one stage or closely related group at a time.
- Use temporary adapters between existing notebook variables and the new configuration classes.
- Do not silently rewrite existing run artifacts.
- Version every persisted schema and provide explicit migrations.
- Put major new behavior behind configuration switches until it is verified.
- Use a separate commit or review checkpoint for every phase.
- Run focused tests and a short real-video smoke test before continuing.

### Phase 0: Record the Current Baseline

Goal: establish a known-good reference before structural changes.

Work:

- Inventory notebooks, modules, artifacts and output paths.
- Record the current responsibilities of notebooks 00 through 04A.
- Select a short representative video range for repeatable smoke tests.
- Record expected track, identity, correction, frame and output counts.
- Add missing baseline storage, correction and framing tests.

Validation:

- Existing notebooks still compile.
- Current tests pass.
- The short range completes the current 01 → 02 → 03 → 04A workflow.

Checkpoint: current behavior is documented and reproducible.

### Phase 1: Add Typed Configuration Models

Goal: introduce configuration classes without changing notebook behavior.

Work:

- Add SharedConfig and the stage configuration classes.
- Add validation, schema versions and JSON serialization.
- Implement configuration merging and field-level provenance.
- Add adapters that build the new objects from existing notebook constants.

Validation:

- Every configuration survives a JSON round trip.
- Invalid and conflicting fields fail clearly.
- Precedence follows defaults < saved < current notebook < parent.

Checkpoint: typed configuration is tested while the existing pipeline remains unchanged.

### Phase 2: Add Context and Run Management

Goal: separate runtime state from configuration.

Work:

- Add PipelineContext and NotebookInputs.
- Add create, resume and clone operations.
- Add source fingerprints, configuration hashes and stage manifests.
- Add never, compatible and required reuse policies.
- Add upstream artifact compatibility checks.

Compatibility:

- Existing run resolution remains available through an adapter.
- Old runs initially load in read-only compatibility mode.

Validation:

- Runs can be created, resumed and cloned safely.
- Incompatible source or configuration changes prevent stale reuse.

Checkpoint: run identity and reusable artifacts are validated consistently.

### Phase 3: Normalize the Scene Model

Goal: make every future stage operate on a scene record.

Work:

- Finalize the SceneRecord schema.
- Represent a whole-video run as one synthetic scene.
- Save accepted and disabled scenes in the top-level run.
- Add context.for_scene and frame-conversion helpers.
- Update notebook 00 to write the new scene manifest.

Compatibility:

- Single-scene mode remains the default.
- Existing non-scene runs appear as one synthetic scene.

Validation:

- Single-scene runs produce one valid scene.
- Multi-scene runs preserve boundaries, order and enabled state.
- Source and scene frame conversions are reversible.

Checkpoint: single-scene and multi-scene processing share one scene abstraction.

### Phase 4: Add Analysis Proxy Infrastructure

Goal: support large and 4K videos efficiently.

Work:

- Add proxy configuration and proxy manifests.
- Create aspect-preserving analysis proxies.
- Validate frame rate, count, duration and timestamps.
- Add normalized coordinates and source/proxy transforms.
- Add original-frame extraction for high-resolution face crops.

Compatibility:

- Proxy use is optional and initially disabled.
- The original-resolution path remains unchanged.

Validation:

- Constant-frame-rate source and proxy frames align exactly.
- Box round trips stay within the agreed pixel tolerance.
- Source face crops correspond to proxy detections.

Checkpoint: analysis can use a proxy while faces and final rendering use the original.

### Phase 5: Migrate Notebook 01

Goal: make observation collection scene-aware and callable outside the notebook.

Work:

- Move reusable observation logic into Python functions.
- Accept SharedConfig, ObservationConfig and PipelineContext.
- Process one scene per invocation.
- Optionally track on the proxy and crop faces from the original.
- Save scene-specific artifacts and manifests.

Validation:

- Compare old and new track counts on the baseline range.
- Verify face frame numbers, crops and embeddings.
- Verify compatible reuse and invalidation.

Checkpoint: notebook 01 and parent execution use the same implementation.

### Phase 6: Migrate Notebook 02 and Gallery Handling

Goal: resolve scene identities through reusable functions.

Work:

- Move identity logic into Python functions.
- Implement per-scene gallery mode first.
- Add combined-gallery construction as a separate substage.
- Keep tracker IDs scene-local while optionally sharing logical Person IDs.
- Save gallery and identity manifests with upstream fingerprints.

Validation:

- Compare identity counts and switch boundaries with the baseline.
- Verify that one global person can map to different scene-local trackers.
- Verify that gallery changes invalidate dependent identities.

Checkpoint: identity resolution works per scene and can share cross-scene face evidence.

### Phase 7: Migrate Notebooks 03 and 03A

Goal: isolate target selection and corrections by scene.

Work:

- Add a safe standalone scene selector.
- Save selected people with run and scene identity.
- Save corrections with Scene ID and source-frame ranges.
- Store normalized manual boxes or transform metadata.
- Add migration support for existing selected-person and correction files.
- Prevent stale state when changing scenes in one kernel.

Validation:

- Select different targets in two scenes without state leakage.
- Verify all four correction actions.
- Verify proxy-drawn boxes map to original coordinates.

Checkpoint: selection and corrections are explicitly scene-aware.

### Phase 8: Migrate Notebook 04A

Goal: render one corrected scene through reusable functions.

Work:

- Move target resolution, framing and rendering into Python functions.
- Accept RenderConfig and a scene context.
- Reset lookahead, transitions and smoothing at each scene boundary.
- Read the original source for the final crop.
- Write scene-specific diagnostic, preview and final outputs.
- Preserve notebook 04 as the automatic baseline.

Validation:

- Compare correction-source and smooth-box counts with the existing 04A.
- Verify correction precedence and missing assigned trackers.
- Verify frame count, dimensions, color and audio behavior.

Checkpoint: one scene renders reproducibly from original resolution with corrections.

### Phase 9: Add Multi-Scene Batch Execution

Goal: process enabled scenes without manually changing notebook state.

Work:

- Iterate over enabled scene contexts.
- Record per-scene stage status.
- Resume at scene boundaries after interruption.
- Skip compatible completed scenes.
- Keep standalone notebooks capable of processing one selected scene.

Validation:

- Interrupt and resume a multi-scene run.
- Confirm completed compatible scenes are skipped.
- Confirm changing one scene does not invalidate unrelated scenes.

Checkpoint: enabled scenes can pass through migrated stages independently and automatically.

### Phase 10: Create Notebook 05

Goal: combine corrected scene outputs.

Work:

- Add CombineConfig.
- Validate order, codec, resolution, frame rate and audio compatibility.
- Concatenate without re-encoding when possible.
- Add an explicit re-encoding path when required.
- Support optional transitions.
- Save a timeline mapping the final output to source scenes.

Validation:

- Verify scene order, duration and audio continuity.
- Verify the final timeline against the generated video.

Checkpoint: corrected scenes can be combined into one traceable final video.

### Phase 11: Create the Scene-Aware Master

Goal: orchestrate all completed reusable stages.

Work:

- Resolve NotebookInputs once.
- Create or resume PipelineContext.
- Load enabled scenes.
- Run observations and gallery construction.
- Resolve identities.
- Load selections and corrections.
- Render corrected scenes.
- Combine final outputs.
- Support ANALYSIS and PRODUCTION modes.

Compatibility:

- Keep the old master until the new master completes the baseline workflow.
- The new master calls the same functions as standalone notebooks.

Validation:

- Complete one single-scene and one multi-scene pipeline.
- Resume both after interruption.
- Compare master output with manual notebook execution.

Checkpoint: the full pipeline works interactively and headlessly.

### Phase 12: Hardening and Cleanup

Goal: remove temporary adapters only after migration is proven.

Work:

- Add schema migration and recovery utilities.
- Add incomplete and corrupt artifact diagnostics.
- Measure performance and memory usage.
- Remove duplicated notebook logic.
- Deprecate old paths with clear messages.
- Remove adapters only after existing runs have a migration route.

Validation:

- Run the complete automated suite.
- Run representative 1080p and 4K projects.
- Verify backward-compatibility documentation.

Checkpoint: the migrated architecture is tested and ready to replace the legacy workflow.

## 16. Current Implementation Status

Last updated: 2026-12-10.

This section records what is already implemented in the current project and distinguishes working foundations from the planned migration architecture.

### 16.1 Implemented pipeline stages

- [x] Scene detection and review notebook.
- [x] Scene manifest serialization through scene storage utilities.
- [x] Interactive scene enable and disable selection.
- [x] Notebook 01 observation collection.
- [x] YOLO person detection and tracker integration.
- [x] Face sampling and InsightFace embedding collection.
- [x] Portable observation storage using JSON, JSONL and NumPy files.
- [x] Notebook 02 logical identity resolution.
- [x] Notebook 03 track/person analysis and target selection.
- [x] Saved target selection through selected_person.json.
- [x] Notebook 03A manual target review.
- [x] Absent, Use Tracker, Ignore Tracker and Use Box corrections.
- [x] Portable correction storage through manual_corrections.jsonl.
- [x] Notebook 04 automatic baseline rendering.
- [x] Notebook 04A correction-aware rendering.
- [x] Reusable correction resolution in manual_corrections.py.
- [x] Correction precedence and real-run planning smoke validation.
- [x] NVENC video encoding.
- [x] Low-resolution browser previews for rendered videos.
- [x] Latest-run registry for scene, observation and resolved stages.
- [x] ANALYSIS and PRODUCTION notebook modes.

### 16.2 Partially implemented foundations

- [~] Scene awareness exists in notebook 00 and scene storage, but notebooks 01–04A do not yet use the final per-scene run structure.
- [~] The current master can run the original stages, but it is not the planned scene-aware master.
- [~] Run reuse exists through latest-run pointers, but it does not yet validate source, configuration and upstream artifact hashes.
- [~] Manual corrections can include Scene ID, but existing runs may contain corrections without complete scene metadata.
- [~] Some processing logic is reusable Python code, but substantial orchestration remains inside notebooks.
- [~] Combined-scene source videos can be processed, but the pipeline does not yet manage and render every detected scene independently.
- [~] Configuration values can be passed through notebook globals, but typed shared/stage configuration and provenance do not yet exist.

### 16.3 Not yet implemented

- [ ] SharedConfig and typed stage configuration classes.
- [ ] PipelineContext and NotebookInputs.
- [ ] Field-level configuration provenance.
- [ ] Run creation, resume and clone APIs.
- [ ] Configuration and artifact compatibility hashes.
- [ ] Explicit never, compatible and required reuse policies.
- [ ] Unified synthetic-scene handling for single-scene runs.
- [ ] Final per-scene storage layout for stages 01–04A.
- [ ] Analysis proxy manifests and coordinate transforms.
- [ ] Original-resolution face extraction driven by proxy observations.
- [ ] Fully migrated scene-aware notebooks 01–04A.
- [ ] Per-scene and combined gallery modes under the new architecture.
- [ ] Automatic multi-scene batch execution and resume.
- [ ] Notebook 05 scene combination and final timeline.
- [ ] New scene-aware master notebook.
- [ ] Complete schema migration and recovery utilities.

### 16.4 Phase tracker

| Phase | Description | Status |
|---|---|---|
| 0 | Record the current baseline | Complete |
| 1 | Typed configuration models | Not started |
| 2 | Context and run management | Not started |
| 3 | Unified scene model | Not started |
| 4 | Analysis proxy infrastructure | Not started |
| 5 | Migrate notebook 01 | Not started |
| 6 | Migrate notebook 02 and galleries | Not started |
| 7 | Migrate notebooks 03 and 03A | Not started |
| 8 | Migrate notebook 04A | Not started |
| 9 | Multi-scene batch execution | Not started |
| 10 | Notebook 05 scene combiner | Not started |
| 11 | Scene-aware master | Not started |
| 12 | Hardening and cleanup | Not started |

### 16.5 Phase 0 baseline

Baseline source run:

~~~text
runs/selected-scenes-full-quality-00000000-00003015
~~~

Source:

~~~text
input/selected-scenes-full-quality.mp4
frames: 0–3014
frame rate: 30000/1001
duration: 100.6005 seconds
selected person: 10
~~~

Full resolved-run counts:

| Artifact | Count |
|---|---:|
| Track frames | 3,015 |
| Track observations | 23,376 |
| Face samples | 17,285 |
| Identity records | 13,772 |
| Manual corrections | 50 |
| Assign Tracker corrections | 22 |
| Manual Box corrections | 26 |
| Person Absent corrections | 1 |
| Ignore Tracker corrections | 1 |

Scene-review baseline:

| Item | Count |
|---|---:|
| Detected and reviewed scenes | 139 |
| Enabled scenes | 72 |
| Disabled scenes | 67 |
| Scene window | frames 0–5231 |

Regression segment selected for future stage comparisons:

~~~text
frames: 0–699
duration: 23.3567 seconds
~~~

Regression-segment counts:

| Artifact | Count |
|---|---:|
| Track frames | 700 |
| Track observations | 5,858 |
| Face samples | 4,326 |
| Identity records | 3,207 |
| Manual corrections | 18 |
| Assign Tracker corrections | 8 |
| Manual Box corrections | 8 |
| Person Absent corrections | 1 |
| Ignore Tracker corrections | 1 |

Verified render outputs:

| Output | Dimensions | Frames | Duration |
|---|---:|---:|---:|
| Automatic final crop | 1080×1920 | 3,015 | 100.6005 s |
| Corrected final crop | 1080×1920 | 3,015 | 100.6005 s |

### 16.6 Phase 0 validation status

- [x] Current notebooks and responsibilities inventoried.
- [x] Existing artifact formats and paths inventoried.
- [x] All eight pipeline notebooks pass static Python syntax validation.
- [x] Latest scene, observation and resolved run pointers recorded.
- [x] Representative regression frame range selected.
- [x] Full-run and regression-range artifact counts recorded.
- [x] Automatic and corrected output metadata verified.
- [x] Correction-aware planning validated against the real resolved run.
- [x] Baseline storage and manual-correction tests added.
- [x] Baseline framing tests added in `tests/test_framing.py`.
- [x] Selected-scene review compatibility restored for the `width` argument and selected-scene subtitle sidecar.
- [x] Complete pytest suite passed: 18 tests in 2.20 seconds.
- [x] Dedicated regression segment completed through 01 → 02 → 03 → 04A at `runs/phase0-baseline-00000000-00000700`.

Phase 0 is complete. The documented baseline, automated suite and real-video regression workflow have all been validated.

Run the automated validation from the project root:

~~~bash
PYTHONPATH=src:. .venv/bin/python -m pytest -q
~~~

To finish the real-video checkpoint, use this explicit run in notebook 03:

~~~python
RUN_DIRECTORY_OVERRIDE = PROJECT_ROOT / "runs" / "phase0-baseline-00000000-00000700"
~~~

Select and save the target person in notebook 03. Then use the same run override in notebook 04A. Notebook 04A will load the saved `selected_person.json` when `TARGET_PERSON_ID` is `None`.
