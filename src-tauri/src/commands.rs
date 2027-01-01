//! The Tauri commands of `docs/01-architecture.md` §IPC between webview and core, and the typed
//! registry `tauri-specta` makes `src/api/bindings.ts` from.
//!
//! Every command is a thin wrapper: it takes the [`AppApi`] out of the managed state and runs one
//! of its methods on a blocking thread, so the webview's IPC never waits on a slow render and a
//! dialog never blocks the main thread. The argument names are the ones `src/api.ts` sends
//! (camelCase on the wire, `photo_id` here). Errors are [`AppError`]: a scope and a plain sentence.

use std::path::PathBuf;
use std::sync::Arc;

use tauri::{AppHandle, State};
use tauri_plugin_dialog::DialogExt;
use tauri_specta::{Builder, collect_commands, collect_events};

use crate::api::AppApi;
use crate::system;
use crate::wire::{
    self, AlbumSaved, AlbumState, AppError, AppInfo, ApplyScope, AutoProvider, AutoStatus,
    ChromaSample, ChromaScatter, ChromaTap, CliLinkResult, CliLinkStatus, CropAspect,
    CropSuggestion, CropView, DepthFar, ErrorScope, ExportEstimate, ExportJob, ExportJobId,
    FaceState, FilmCatalogue, FocusPlaneResult, GradeRoundInfo, HistogramData, ImportResult,
    LensInfo, Look, LookId, LookInput, LooksImportResult, MapFrom, MaskFindPrompt, MaskFindResult,
    MaskKind, MaskView, MenuState, NodeId, Num, OpenKind, Orientation, PasteReport, Perspective,
    PerspectiveLine, PerspectiveSolve, PhotoId, PixelSample, Preferences, PreferencesPatch,
    PresetApplyReport, PresetEntry, PresetExported, PresetGroup, PresetInspect, PresetList,
    PresetSource, ReferenceInfo, ResolvedSettings, SessionChange, SessionState, SettingsPatch,
    SourceRecognition, SurfaceDepth, ThumbnailReady, UngroupPlan, UsedGradeRound, ViewportInfo,
    ViewportInput, ViewportMode, ViewportRect, WatchStatus,
};

/// The managed state: the command handlers, or why the application could not start.
pub struct AppState {
    api: Result<Arc<AppApi>, AppError>,
}

impl AppState {
    /// A running application.
    #[must_use]
    pub fn ready(api: Arc<AppApi>) -> Self {
        Self { api: Ok(api) }
    }

    /// An application that could not start (no data folder, …): every command answers with `error`.
    #[must_use]
    pub fn failed(error: AppError) -> Self {
        Self { api: Err(error) }
    }

    /// The command handlers.
    ///
    /// # Errors
    ///
    /// The error the application could not start with.
    pub fn api(&self) -> Result<Arc<AppApi>, AppError> {
        self.api.clone()
    }
}

/// Runs a handler on a blocking thread.
async fn run<T, F>(state: &State<'_, AppState>, f: F) -> Result<T, AppError>
where
    T: Send + 'static,
    F: FnOnce(Arc<AppApi>) -> Result<T, AppError> + Send + 'static,
{
    let api = state.api()?;
    tauri::async_runtime::spawn_blocking(move || f(api))
        .await
        .map_err(AppError::internal)?
}

// --- Session ----------------------------------------------------------------------------------

/// `open_paths(paths)`: starts a session or adds photos.
#[tauri::command]
#[specta::specta]
pub async fn open_paths(
    state: State<'_, AppState>,
    paths: Vec<String>,
) -> Result<SessionState, AppError> {
    run(&state, move |api| api.open_paths(&paths)).await
}

/// `open_dialog(kind)`: asks for files or a folder with the system's dialog, then opens them.
/// `null` when the dialog is cancelled, or when an album is chosen while the open one has unsaved changes and the person answers
/// Cancel to "Save changes to the album …?" (`docs/31` section 4). The files dialog has one filter, "Photos and albums" (`arw`, `ARW`,
/// `dng`, `DNG`, `raf`, `RAF`, `ymalbum`): an album chosen opens as an album, on its own.
#[tauri::command]
#[specta::specta]
pub async fn open_dialog(
    app: AppHandle,
    state: State<'_, AppState>,
    kind: OpenKind,
) -> Result<Option<SessionState>, AppError> {
    run(&state, move |api| {
        let start = api
            .preferences_get()?
            .last_used_folders
            .open
            .map(PathBuf::from);
        let mut dialog = app.dialog().file().set_title(match kind {
            OpenKind::Files => "Open photos or an album",
            OpenKind::Folder => "Open a folder of raw files",
        });
        if let Some(dir) = start.filter(|d| d.is_dir()) {
            dialog = dialog.set_directory(dir);
        }
        let paths: Vec<String> = match kind {
            OpenKind::Files => dialog
                .add_filter(
                    crate::album::OPEN_FILTER_NAME,
                    &crate::album::OPEN_FILTER_EXTENSIONS,
                )
                .blocking_pick_files()
                .unwrap_or_default()
                .into_iter()
                .filter_map(|p| p.into_path().ok())
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
            OpenKind::Folder => dialog
                .blocking_pick_folder()
                .and_then(|p| p.into_path().ok())
                .map(|p| vec![p.to_string_lossy().into_owned()])
                .unwrap_or_default(),
        };
        if paths.is_empty() {
            return Ok(None);
        }
        // An album replaces the session: the open one's unsaved changes are asked about first. A refusal (two albums, an album with
        // photos) is the same sentence whether or not the question was needed, so it comes first.
        if crate::album::is_album_choice(&paths)? && !crate::album::confirm_close(&app, &api)? {
            return Ok(None);
        }
        api.open_paths(&paths).map(Some)
    })
    .await
}

/// `cancel_open()`: stops the `open_paths` or `open_dialog` call that is reading files; the files read so far stay.
#[tauri::command]
#[specta::specta]
pub async fn cancel_open(state: State<'_, AppState>) -> Result<(), AppError> {
    run(&state, |api| {
        api.cancel_open();
        Ok(())
    })
    .await
}

/// `session_state()`.
#[tauri::command]
#[specta::specta]
pub async fn session_state(state: State<'_, AppState>) -> Result<SessionState, AppError> {
    run(&state, |api| api.session_state()).await
}

/// `close_session()`: forgets the session; running exports keep going.
#[tauri::command]
#[specta::specta]
pub async fn close_session(state: State<'_, AppState>) -> Result<(), AppError> {
    run(&state, |api| {
        api.close_session();
        Ok(())
    })
    .await
}

/// `set_current(photo_id)`.
#[tauri::command]
#[specta::specta]
pub async fn set_current(state: State<'_, AppState>, photo_id: PhotoId) -> Result<(), AppError> {
    run(&state, move |api| api.set_current(photo_id)).await
}

/// `remove_photos(photo_ids)`: takes photos out of the filmstrip. The files on disk are not touched; the photos' edits go with
/// them, in memory only. The last removal can be undone with `restore_photos`.
#[tauri::command]
#[specta::specta]
pub async fn remove_photos(
    state: State<'_, AppState>,
    photo_ids: Vec<PhotoId>,
) -> Result<SessionChange, AppError> {
    run(&state, move |api| api.remove_photos(&photo_ids)).await
}

/// `restore_photos()`: puts back the photos of the last `remove_photos`, where they were, with their settings.
#[tauri::command]
#[specta::specta]
pub async fn restore_photos(state: State<'_, AppState>) -> Result<SessionChange, AppError> {
    run(&state, |api| api.restore_photos()).await
}

/// `set_picked(photo_id, picked)`.
#[tauri::command]
#[specta::specta]
pub async fn set_picked(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    picked: bool,
) -> Result<(), AppError> {
    run(&state, move |api| api.set_picked(photo_id, picked)).await
}

// --- Settings ---------------------------------------------------------------------------------

/// `get_settings(photo_id)`: the resolved settings with the Auto flags.
#[tauri::command]
#[specta::specta]
pub async fn get_settings(
    state: State<'_, AppState>,
    photo_id: PhotoId,
) -> Result<ResolvedSettings, AppError> {
    run(&state, move |api| api.get_settings(photo_id)).await
}

/// `update_settings(photo_id, patch)`: any control change; returns the settings resolved.
#[tauri::command]
#[specta::specta]
pub async fn update_settings(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    patch: SettingsPatch,
) -> Result<ResolvedSettings, AppError> {
    // Stamped for the timeline of a slider tick when `YM_PERF` is on (`timeline`): a flag check otherwise.
    let tick = crate::timeline::begin_update();
    let reply = run(&state, move |api| api.update_settings(photo_id, &patch)).await;
    crate::timeline::end_update(tick);
    reply
}

/// `perf_report(report)`: the page's stamps of the slider ticks and clicks of the last second, as a string of JSON
/// (`src/perfTimeline.ts`), joined with the shell's own and written to the local log (`timeline`). Sent only when the page was told to
/// measure (`YM_PERF`); with the switch off it does nothing. Nothing leaves the machine.
#[tauri::command]
#[specta::specta]
pub async fn perf_report(report: String) -> Result<(), AppError> {
    crate::timeline::report(&report);
    Ok(())
}

/// `apply_look(scope, look_id, intensity)`: to This photo, the Picked photos or All.
#[tauri::command]
#[specta::specta]
pub async fn apply_look(
    state: State<'_, AppState>,
    scope: ApplyScope,
    look_id: LookId,
    intensity: Num,
) -> Result<(), AppError> {
    run(&state, move |api| {
        api.apply_look(scope, &look_id, intensity.0)
    })
    .await
}

/// `rerun_auto(photo_id)`: recomputes the automatic estimates.
#[tauri::command]
#[specta::specta]
pub async fn rerun_auto(
    state: State<'_, AppState>,
    photo_id: PhotoId,
) -> Result<ResolvedSettings, AppError> {
    run(&state, move |api| api.rerun_auto(photo_id)).await
}

/// `copy_settings(photo_id)`: the photo's settings as a patch to paste onto other photos (not the
/// crop, the orientation or the Pick white point).
#[tauri::command]
#[specta::specta]
pub async fn copy_settings(
    state: State<'_, AppState>,
    photo_id: PhotoId,
) -> Result<SettingsPatch, AppError> {
    run(&state, move |api| api.copy_settings(photo_id)).await
}

/// `ungroup_nodes(photo_id, node)`: the patch that turns the Reference Grade `node` into ordinary nodes of the photo's graph, with
/// the new ids (`docs/35` section 4.5). Nothing changes: send the patch with `update_settings`, so that it is one undo step.
#[tauri::command]
#[specta::specta]
pub async fn ungroup_nodes(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    node: u32,
) -> Result<UngroupPlan, AppError> {
    run(&state, move |api| api.ungroup_nodes(photo_id, node)).await
}

/// `paste_settings(photo_ids, patch)`: applies a copied patch to those photos in one call; the
/// answer says which took it (with each one's change as an undo step) and which were skipped.
#[tauri::command]
#[specta::specta]
pub async fn paste_settings(
    state: State<'_, AppState>,
    photo_ids: Vec<PhotoId>,
    patch: SettingsPatch,
) -> Result<PasteReport, AppError> {
    run(&state, move |api| api.paste_settings(&photo_ids, &patch)).await
}

// Not `async` on purpose, for the reason given at `viewport_set_rect` below: the webview sends this
// on every flip of the three flags, and two calls on worker threads of their own could overtake
// each other, or swap items one by one on the main thread, and leave the menu in a mixed state. A
// command that is not `async` runs on the main thread in the order the webview sent them.
/// `set_menu_state(state)`: switches the Edit menu's settings items on or off.
#[tauri::command]
#[specta::specta]
pub fn set_menu_state(app: AppHandle, state: MenuState) -> Result<(), AppError> {
    crate::menu::apply_state(&app, &state).map_err(AppError::internal)?;
    // The ticks of Apply Preset are about the current photo: made again when the item is switched on, which the page does for each
    // developed photo it comes to (the first listing is made then too).
    if state.apply_preset {
        crate::menu::refresh_presets(&app);
    }
    Ok(())
}

/// `histogram(photo_id, at)`: the RGB histogram of the signal at a node (`docs/01`): the input of
/// its curve, or `"input"`, the Input's output; `null` is Main's, the photo as it is rendered now. With `inner`, `at` names a Reference
/// Grade container and the signal is that of its inner node with this inner id (`docs/35` section 3.3).
#[tauri::command]
#[specta::specta]
pub async fn histogram(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    at: Option<NodeId>,
    inner: Option<u32>,
) -> Result<HistogramData, AppError> {
    run(&state, move |api| api.histogram(photo_id, at, inner)).await
}

/// `chroma_scatter(photo_id, at)`: the photo's colours at the input of a node's colour warp, for
/// its plane; `null` is Main's. `inner` as for `histogram`.
#[tauri::command]
#[specta::specta]
pub async fn chroma_scatter(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    at: Option<NodeId>,
    inner: Option<u32>,
) -> Result<ChromaScatter, AppError> {
    run(&state, move |api| api.chroma_scatter(photo_id, at, inner)).await
}

/// `suggest_crop(photo_id, aspect, orientation, angle_deg, perspective)`: Auto crop's proposal
/// (`docs/20-auto-crop.md` §3). With a perspective correction the angle and the correction stay and the
/// frames lie inside the corrected photo (`docs/40` section 4.1).
#[tauri::command]
#[specta::specta]
pub async fn suggest_crop(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    aspect: CropAspect,
    orientation: Orientation,
    angle_deg: Num,
    perspective: Option<Perspective>,
) -> Result<CropSuggestion, AppError> {
    run(&state, move |api| {
        api.suggest_crop(photo_id, aspect, orientation, angle_deg, perspective)
    })
    .await
}

/// `solve_perspective(photo_id, lines, orientation, aspect)`: the angles that make the lines drawn on the
/// photo upright and level (`docs/40` section 4.1).
#[tauri::command]
#[specta::specta]
pub async fn solve_perspective(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    lines: Vec<PerspectiveLine>,
    orientation: Orientation,
    aspect: Num,
) -> Result<PerspectiveSolve, AppError> {
    run(&state, move |api| {
        api.solve_perspective(photo_id, &lines, orientation, aspect)
    })
    .await
}

/// `perspective_patch(photo_id, at, side_px)`: the magnifier's picture around a photo point, as an address
/// on `ym-frame` (`docs/40` section 4.1).
#[tauri::command]
#[specta::specta]
pub async fn perspective_patch(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    at: [Num; 2],
    side_px: u32,
) -> Result<String, AppError> {
    run(&state, move |api| {
        api.perspective_patch(photo_id, at, side_px)
    })
    .await
}

// --- Viewport ---------------------------------------------------------------------------------

/// `viewport_info()` (addition): which backend draws the photo, `native` or `fallback`.
#[tauri::command]
#[specta::specta]
pub async fn viewport_info(state: State<'_, AppState>) -> Result<ViewportInfo, AppError> {
    run(&state, |api| Ok(api.viewport_info())).await
}

// Not `async`, as `viewport_set_rect` below: a drag in the Crop panel sends one call per step, and they have
// to take effect in the order sent. The handler only records the view and wakes the viewport worker.
/// `viewport_set_crop(photo_id, crop)`: the view of the current photo as the open Crop panel shows it, the whole crop canvas at this
/// angle, correction and orientation; `None` ends it. Nothing stored changes.
#[tauri::command]
#[specta::specta]
pub fn viewport_set_crop(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    crop: Option<CropView>,
) -> Result<(), AppError> {
    state.api()?.viewport_set_crop(photo_id, crop.as_ref())
}

// Not `async` on purpose: Tauri runs a command that is not `async` on the main thread, one after
// the other in the order the webview sent them, while every `async` command is handed to a worker
// thread of its own. A window being resized sends a rectangle per frame, and two of them that
// overtook each other would leave the photo at the size of the second to last. The handler only
// records the rectangle and wakes the viewport worker, so it never makes the main thread wait.
/// `viewport_set_rect(rect)`: where the photo cell is.
#[tauri::command]
#[specta::specta]
pub fn viewport_set_rect(state: State<'_, AppState>, rect: ViewportRect) -> Result<(), AppError> {
    // Timed (with `YM_PERF`, and in development builds): this runs on the main thread.
    let _timer = crate::perf::timer(crate::perf::Timed::SetRect);
    state.api()?.viewport_set_rect(&rect)
}

/// `viewport_input(event)`: pointer input over the photo.
#[tauri::command]
#[specta::specta]
pub async fn viewport_input(
    state: State<'_, AppState>,
    event: ViewportInput,
) -> Result<(), AppError> {
    run(&state, move |api| api.viewport_input(&event)).await
}

/// `viewport_set_mode(mode, mask_view)`: Fit, or a fixed zoom, and the mask view of the node view: a
/// corrector's mask shown over the photo or alone, `None` for the photo (`docs/23` section 5.8).
#[tauri::command]
#[specta::specta]
pub async fn viewport_set_mode(
    state: State<'_, AppState>,
    mode: ViewportMode,
    mask_view: Option<MaskView>,
) -> Result<(), AppError> {
    run(&state, move |api| {
        api.viewport_set_mode(&mode, mask_view.as_ref())
    })
    .await
}

/// `set_before(before)`: the photo before the look and the display transform.
#[tauri::command]
#[specta::specta]
pub async fn set_before(state: State<'_, AppState>, before: bool) -> Result<(), AppError> {
    run(&state, move |api| {
        api.set_before(before);
        Ok(())
    })
    .await
}

/// `sample_pixel(x, y)`: display values under a point of the photo cell.
#[tauri::command]
#[specta::specta]
pub async fn sample_pixel(
    state: State<'_, AppState>,
    x: Num,
    y: Num,
) -> Result<PixelSample, AppError> {
    run(&state, move |api| api.sample_pixel(x.0, y.0)).await
}

/// `sample_chroma(x, y, at, tap, radius_px)`: the chroma under a point of the photo cell (Pick colour; `null` for `at` is Main's).
/// `tap` is `warp_input` (or `null`): at the input of the node's colour warp, after its trim and grade; or `node_input`:
/// at the picture the node reads, before its trim and grade, which is what a Colour range selects on. `null` on the paper
/// around the photo. The answer also carries `tone`, the mean of the three codes. `radius_px` (left out: 0) reads the mean
/// colour of the square of `2 * radius_px + 1` pixels about the point (`docs/32` section 3.11). With `inner`, `at` names a Reference
/// Grade container and the colour is read in its inner node with this inner id, at the picture that comes into it (`docs/35` section 3.3).
#[tauri::command]
#[specta::specta]
pub async fn sample_chroma(
    state: State<'_, AppState>,
    x: Num,
    y: Num,
    at: Option<NodeId>,
    tap: Option<ChromaTap>,
    radius_px: Option<Num>,
    inner: Option<u32>,
) -> Result<Option<ChromaSample>, AppError> {
    run(&state, move |api| {
        api.sample_chroma_radius(x.0, y.0, at, inner, tap, radius_px.map_or(0.0, |r| r.0))
    })
    .await
}

/// `viewport_map_points(points, from)` (`docs/23` sections 3.6 and 9): maps points between the photo frame and the cell,
/// for the handles and outlines the page draws over the photo. `from` is `photo` (points in the photo frame, answered as
/// CSS pixels from the cell's corner, which may lie outside the cell) or `cell` (CSS pixels, answered as photo-frame
/// fractions, `null` for a point on the paper). One answer per point, in order.
#[tauri::command]
#[specta::specta]
pub async fn viewport_map_points(
    state: State<'_, AppState>,
    points: Vec<[Num; 2]>,
    from: MapFrom,
) -> Result<Vec<Option<[Num; 2]>>, AppError> {
    run(&state, move |api| api.viewport_map_points(&points, from)).await
}

/// `mask_kinds()` (`docs/23` section 9): the kinds of mask this machine can make now. The Add mask menu lists exactly
/// these.
#[tauri::command]
#[specta::specta]
pub async fn mask_kinds(state: State<'_, AppState>) -> Result<Vec<MaskKind>, AppError> {
    run(&state, |api| api.mask_kinds()).await
}

/// `mask_find(photo_id, node, mask, prompt)` (`docs/23` section 9): runs SAM for the Object row `mask` of `node` with the
/// person's click or box added, and answers what the row's `points` and `box` become, or that nothing was found. It changes no
/// settings: the page sends a found answer as one row patch (one undo step). It waits for the encoder if it is still
/// running. With `inner`, `node` is a Reference Grade container and the row is that of its inner node with this inner id (`docs/35`
/// section 3.3).
#[tauri::command]
#[specta::specta]
pub async fn mask_find(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    node: u32,
    mask: u32,
    prompt: MaskFindPrompt,
    inner: Option<u32>,
) -> Result<MaskFindResult, AppError> {
    run(&state, move |api| {
        api.mask_find(photo_id, node, inner, mask, prompt)
    })
    .await
}

/// `sample_depth(photo_id, x, y)` (`docs/23` section 9, Pick depth): the far limit `{ far }` for the depth at the
/// photo-frame point, or null when no depth map can be made. It changes no settings: the page writes the answer
/// as one row patch (one undo step). It waits for the depth map if the worker is still making it.
#[tauri::command]
#[specta::specta]
pub async fn sample_depth(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    x: Num,
    y: Num,
) -> Result<Option<DepthFar>, AppError> {
    run(&state, move |api| api.sample_depth(photo_id, x, y)).await
}

/// `focus_plane(photo_id)` (`docs/23` section 9, Focus plane): the far limit for the plane the camera focused on, or why
/// there is none (`no_focus_point` at once, `map_failed`). It changes no settings: the page writes the limit as one row patch
/// (one undo step).
#[tauri::command]
#[specta::specta]
pub async fn focus_plane(
    state: State<'_, AppState>,
    photo_id: PhotoId,
) -> Result<FocusPlaneResult, AppError> {
    run(&state, move |api| api.focus_plane(photo_id)).await
}

/// `retry_surface(photo_id)` (`docs/36` section 3.7, "Try again"): starts the surface of a photo again after it failed. It
/// returns at once; `surface_state` says how the worker ended. It changes no settings.
#[tauri::command]
#[specta::specta]
pub async fn retry_surface(state: State<'_, AppState>, photo_id: PhotoId) -> Result<(), AppError> {
    run(&state, move |api| api.retry_surface(photo_id)).await
}

/// `prepare_removals(photo_id)` (`docs/37` section 3.3): asks the core to start or refresh the analyses of the photo's removals. It
/// returns at once; `removal_state` says how the worker goes. It changes no settings.
#[tauri::command]
#[specta::specta]
pub async fn prepare_removals(
    state: State<'_, AppState>,
    photo_id: PhotoId,
) -> Result<(), AppError> {
    run(&state, move |api| api.prepare_removals(photo_id)).await
}

/// `retry_removals(photo_id)` (`docs/37` section 3.3, "Try again"): asks again for the removals whose analysis failed for a reason of
/// the picture or a model. It returns at once; `removal_state` says how the worker goes. It changes no settings.
#[tauri::command]
#[specta::specta]
pub async fn retry_removals(state: State<'_, AppState>, photo_id: PhotoId) -> Result<(), AppError> {
    run(&state, move |api| api.retry_removals(photo_id)).await
}

/// `relight_surface_depth(photo_id, points)` (`docs/36` section 2.4): `rho` under photo-frame points for the photo's surface and the
/// focal length, to draw the Reach ring and the beam's outline at the depth of the surface under a handle. It reads the surface the
/// cache has and starts none: null while there is none. It changes nothing.
#[tauri::command]
#[specta::specta]
pub async fn relight_surface_depth(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    points: Vec<[Num; 2]>,
) -> Result<Option<SurfaceDepth>, AppError> {
    run(&state, move |api| {
        Ok(api.relight_surface_depth(photo_id, &points))
    })
    .await
}

/// `retry_depth(photo_id)` (`docs/23` section 4.8, "Try again"): starts the depth map of a photo again after it failed. It
/// returns at once; `depth_state` says how the worker ended. It changes no settings.
#[tauri::command]
#[specta::specta]
pub async fn retry_depth(state: State<'_, AppState>, photo_id: PhotoId) -> Result<(), AppError> {
    run(&state, move |api| api.retry_depth(photo_id)).await
}

/// `face_state(photo_id)` (`docs/27` section 10, S-11b): where the faces of the photo are, for the panel of a Face Refinement node:
/// `finding`, `ready` with the numbered faces and their boxes (none is a valid answer), `failed` with the sentence, or
/// `models_missing`. It changes nothing and starts nothing; `face_state` events say when it changes.
#[tauri::command]
#[specta::specta]
pub async fn face_state(
    state: State<'_, AppState>,
    photo_id: PhotoId,
) -> Result<FaceState, AppError> {
    run(&state, move |api| api.face_state(photo_id)).await
}

// --- References (`docs/35` section 9) -----------------------------------------------------------

/// `reference_choose_file(photo_id, node_id)`: the system's open panel for a picture (JPEG, PNG or TIFF), then the file as the node's
/// reference. `null` when the panel is cancelled. The file is only read; the core holds the reduced pictures for the session. A file
/// that cannot be used is an error whose message is the sentence of `docs/34` section 9.3.
#[tauri::command]
#[specta::specta]
pub async fn reference_choose_file(
    app: AppHandle,
    state: State<'_, AppState>,
    photo_id: PhotoId,
    node_id: u32,
) -> Result<Option<ReferenceInfo>, AppError> {
    run(&state, move |api| {
        let picked = app
            .dialog()
            .file()
            .set_title("Choose a reference picture")
            .add_filter("Pictures", &["jpg", "jpeg", "png", "tif", "tiff"])
            .blocking_pick_file()
            .and_then(|p| p.into_path().ok());
        match picked {
            Some(path) => api
                .reference_choose_path(photo_id, node_id, &path, None)
                .map(Some),
            None => Ok(None),
        }
    })
    .await
}

/// `reference_choose_photo(photo_id, node_id, other_id, label)`: another photo of the session as the node's reference, rendered through
/// its own settings. `label` is what the card says under the thumbnail ("Photo 3 of 7").
#[tauri::command]
#[specta::specta]
pub async fn reference_choose_photo(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    node_id: u32,
    other_id: PhotoId,
    label: String,
) -> Result<ReferenceInfo, AppError> {
    run(&state, move |api| {
        api.reference_choose_photo(photo_id, node_id, other_id, &label)
    })
    .await
}

/// `clear_reference(photo_id, node_id)`: lets go of the node's reference.
#[tauri::command]
#[specta::specta]
pub async fn clear_reference(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    node_id: u32,
) -> Result<(), AppError> {
    run(&state, move |api| {
        api.clear_reference(photo_id, node_id);
        Ok(())
    })
    .await
}

/// `start_grade(photo_id, node_id, provider, start_over)` (`docs/35` section 5, AG-09): starts the grade of a Reference Grade container
/// with Claude Code (`claude`) or Antigravity (`agy`). It answers at once, with the sentence for the person when the grade cannot start (no
/// reference, no consent, the program is not signed in); a grade that starts says how it goes with the events `grade_progress`,
/// `grade_round` and, last, `grade_ended`, which carries the one patch to apply with `update_settings`. `start_over` empties the inner
/// graph first.
#[tauri::command]
#[specta::specta]
pub async fn start_grade(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    node_id: u32,
    provider: AutoProvider,
    start_over: bool,
) -> Result<(), AppError> {
    run(&state, move |api| {
        api.start_grade(photo_id, node_id, provider, start_over)
    })
    .await
}

/// `cancel_grade(photo_id, node_id)`: cancels the grade of a node; the last good round stays and `grade_ended` follows. Answers whether a
/// grade was running.
#[tauri::command]
#[specta::specta]
pub async fn cancel_grade(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    node_id: u32,
) -> Result<bool, AppError> {
    run(&state, move |api| Ok(api.cancel_grade(photo_id, node_id))).await
}

/// `grade_rounds(photo_id, node_id)`: the rounds of the node's last grade of this session, for the Rounds tab. Memory only.
#[tauri::command]
#[specta::specta]
pub async fn grade_rounds(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    node_id: u32,
) -> Result<Vec<GradeRoundInfo>, AppError> {
    run(&state, move |api| api.grade_rounds(photo_id, node_id)).await
}

/// `use_grade_round(photo_id, node_id, round)`: the patch that puts a round back; apply it with `update_settings` (one undo step).
#[tauri::command]
#[specta::specta]
pub async fn use_grade_round(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    node_id: u32,
    round: u32,
) -> Result<UsedGradeRound, AppError> {
    run(&state, move |api| {
        api.use_grade_round(photo_id, node_id, round)
    })
    .await
}

/// `grade_consent_set(provider, agreed)`: records the person's answer to "Grade with Claude Code?" (`docs/35` section 7.5). A grade does
/// not start without a yes. Answers the preferences.
#[tauri::command]
#[specta::specta]
pub async fn grade_consent_set(
    state: State<'_, AppState>,
    provider: AutoProvider,
    agreed: bool,
) -> Result<Preferences, AppError> {
    run(&state, move |api| api.grade_consent_set(provider, agreed)).await
}

/// `face_crop(photo_id, number)` (`docs/27` S-11c): the picture of face `number` (1-based) for the Faces card. The answer is the address
/// of a PNG of 104 x 104 px on the `ym-frame` scheme (`ym-frame://localhost/<launch>/look-<photo>-<n>.png`, `http://ym-frame.localhost/…`
/// on Windows): a square around the face's box, 1.4 times its larger side, from the picture the faces were found on (the Input's colour,
/// without the retouch). Made at the thumbnails' priority and cancelled when the person moves to another photo. It fails with a plain
/// sentence before the faces are known and for a number the photo does not have.
#[tauri::command]
#[specta::specta]
pub async fn face_crop(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    number: u32,
) -> Result<String, AppError> {
    run(&state, move |api| api.face_crop(photo_id, number)).await
}

// --- Lens -------------------------------------------------------------------------------------

/// `lens_list()`: the lenses of the Lens card's menu, in menu order, with their names, lines and
/// starting amounts. Empty when the lens data could not be loaded.
#[tauri::command]
#[specta::specta]
pub async fn lens_list(state: State<'_, AppState>) -> Result<Vec<LensInfo>, AppError> {
    run(&state, |api| api.lens_list()).await
}

// --- Looks ------------------------------------------------------------------------------------

/// `looks_list()`.
#[tauri::command]
#[specta::specta]
pub async fn looks_list(state: State<'_, AppState>) -> Result<Vec<Look>, AppError> {
    run(&state, |api| api.looks_list()).await
}

/// `look_thumbnail(photo_id, look_id)`: the photo through one look. The answer is the address of
/// a PNG of at most 240 px on the `ym-frame` scheme
/// (`ym-frame://localhost/<launch>/look-<photo>-<n>.png`, `http://ym-frame.localhost/…` on
/// Windows), like `thumbnail_ready`'s.
#[tauri::command]
#[specta::specta]
pub async fn look_thumbnail(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    look_id: LookId,
) -> Result<String, AppError> {
    run(&state, move |api| api.look_thumbnail(photo_id, &look_id)).await
}

// --- Albums (`docs/31`) -----------------------------------------------------------------------

/// `album_open(path)`: opens an album, replacing the session. The question about the open album's unsaved changes is the page's,
/// before this call (for Close Session and a drop); `open_dialog` asks it itself.
#[tauri::command]
#[specta::specta]
pub async fn album_open(
    state: State<'_, AppState>,
    path: String,
) -> Result<SessionState, AppError> {
    run(&state, move |api| api.album_open(&path)).await
}

/// `album_save(as_new)`: writes the session as an album. With `as_new`, or when there is no album file yet, the system's save panel
/// asks where first (`Lisbon.ymalbum`, in the first photo's folder; Save As starts in the album's folder with its name); otherwise
/// it writes in place with no question. `null` when the person cancels the panel.
#[tauri::command]
#[specta::specta]
pub async fn album_save(
    app: AppHandle,
    state: State<'_, AppState>,
    as_new: bool,
) -> Result<Option<AlbumSaved>, AppError> {
    run(&state, move |api| crate::album::save(&app, &api, as_new)).await
}

/// `album_state()`: the open album, or `null`.
#[tauri::command]
#[specta::specta]
pub async fn album_state(state: State<'_, AppState>) -> Result<Option<AlbumState>, AppError> {
    run(&state, |api| api.album_state()).await
}

// --- Presets (`docs/30`) ----------------------------------------------------------------------

/// `presets_list(photo_id)`: the presets, the damaged files and the folder; `photo_id` (or `null`) is the photo `matches` is about.
#[tauri::command]
#[specta::specta]
pub async fn presets_list(
    state: State<'_, AppState>,
    photo_id: Option<PhotoId>,
) -> Result<PresetList, AppError> {
    run(&state, move |api| api.presets_list(photo_id)).await
}

/// `preset_inspect(source)`: the groups the Save dialog ticks.
#[tauri::command]
#[specta::specta]
pub async fn preset_inspect(
    state: State<'_, AppState>,
    source: PresetSource,
) -> Result<PresetInspect, AppError> {
    run(&state, move |api| api.preset_inspect(&source)).await
}

/// `preset_save(name, groups, source, replace)`: makes the preset from a photo or a settings file and writes it.
#[tauri::command]
#[specta::specta]
pub async fn preset_save(
    state: State<'_, AppState>,
    name: String,
    groups: Vec<PresetGroup>,
    source: PresetSource,
    replace: bool,
) -> Result<PresetEntry, AppError> {
    run(&state, move |api| {
        api.preset_save(&name, &groups, &source, replace)
    })
    .await
}

/// `preset_update(name, photo_id)`: the photo's values again for the preset's own groups.
#[tauri::command]
#[specta::specta]
pub async fn preset_update(
    state: State<'_, AppState>,
    name: String,
    photo_id: PhotoId,
) -> Result<PresetEntry, AppError> {
    run(&state, move |api| api.preset_update(&name, photo_id)).await
}

/// `preset_rename(name, new_name)`.
#[tauri::command]
#[specta::specta]
pub async fn preset_rename(
    state: State<'_, AppState>,
    name: String,
    new_name: String,
) -> Result<PresetEntry, AppError> {
    run(&state, move |api| api.preset_rename(&name, &new_name)).await
}

/// `preset_apply(name, photo_ids)`: applies a preset to photos as a paste does.
#[tauri::command]
#[specta::specta]
pub async fn preset_apply(
    state: State<'_, AppState>,
    name: String,
    photo_ids: Vec<PhotoId>,
) -> Result<PresetApplyReport, AppError> {
    run(&state, move |api| api.preset_apply(&name, &photo_ids)).await
}

/// `preset_remove(name)`: the file to the Trash.
#[tauri::command]
#[specta::specta]
pub async fn preset_remove(state: State<'_, AppState>, name: String) -> Result<(), AppError> {
    run(&state, move |api| api.preset_remove(&name)).await
}

/// `preset_remove_file(file)`: a damaged file to the Trash, by its file name.
#[tauri::command]
#[specta::specta]
pub async fn preset_remove_file(state: State<'_, AppState>, file: String) -> Result<(), AppError> {
    run(&state, move |api| api.preset_remove_file(&file)).await
}

/// `preset_export(name)`: the system's save panel (suggested name `Warm evening.ympreset`) and the file written there. `null` when
/// the person cancels.
#[tauri::command]
#[specta::specta]
pub async fn preset_export(
    app: AppHandle,
    state: State<'_, AppState>,
    name: String,
) -> Result<Option<PresetExported>, AppError> {
    run(&state, move |api| {
        crate::album::export_preset(&app, &api, &name)
    })
    .await
}

/// `preset_choose_export()` (addition, for New Preset from Exported Photo…, `docs/30` section 12): the system's open panel for a photo
/// Yellowmoon exported. The path, or `null` when cancelled; the page reads it with `preset_inspect({ kind: "file", path })`.
#[tauri::command]
#[specta::specta]
pub async fn preset_choose_export(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<Option<String>, AppError> {
    run(&state, move |_| {
        Ok(crate::album::choose_exported_photo(&app))
    })
    .await
}

/// `presets_import_dialog()`: the system's open panel for `.ympreset` files (several), then the import. `null` when cancelled.
#[tauri::command]
#[specta::specta]
pub async fn presets_import_dialog(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<Option<ImportResult>, AppError> {
    run(&state, move |api| {
        crate::album::import_presets_dialog(&app, &api)
    })
    .await
}

/// `presets_import(paths, replace)`: for dropped files, and for Replace after the question.
#[tauri::command]
#[specta::specta]
pub async fn presets_import(
    state: State<'_, AppState>,
    paths: Vec<String>,
    replace: bool,
) -> Result<ImportResult, AppError> {
    run(&state, move |api| api.presets_import(&paths, replace)).await
}

/// `preset_reveal(name)`: shows the preset's file in Finder.
#[tauri::command]
#[specta::specta]
pub async fn preset_reveal(state: State<'_, AppState>, name: String) -> Result<(), AppError> {
    run(&state, move |api| {
        system::reveal_in_finder(&api.preset_reveal_path(&name)?)
    })
    .await
}

/// `preset_thumbnail(photo_id, name)`: the photo with the preset applied. The answer is the address of a PNG of at most 240 px on the
/// `ym-frame` scheme, like `look_thumbnail`'s; rejects with scope `presets` when the preset is gone.
#[tauri::command]
#[specta::specta]
pub async fn preset_thumbnail(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    name: String,
) -> Result<String, AppError> {
    run(&state, move |api| api.preset_thumbnail(photo_id, &name)).await
}

/// `film_catalogue()` (`docs/24` section 4.1): the camera films and papers the Film node's pickers list, from `names.json`, with the
/// credit, disclaimer and trademark lines.
#[tauri::command]
#[specta::specta]
pub async fn film_catalogue(state: State<'_, AppState>) -> Result<FilmCatalogue, AppError> {
    run(&state, |api| api.film_catalogue()).await
}

/// `film_tile(photo_id, node, stock)` (`docs/24` section 4.4): the photo through one stock in Film node `node`, at the photo's
/// settings. The answer is the address of a PNG of at most 240 px on the `ym-frame` scheme
/// (`ym-frame://localhost/<launch>/look-<photo>-<n>.png`), made at the thumbnails' priority and cancelled when the person moves to
/// another photo. With `inner`, `node` is a Reference Grade container and the Film node is its inner node with this inner id.
#[tauri::command]
#[specta::specta]
pub async fn film_tile(
    state: State<'_, AppState>,
    photo_id: PhotoId,
    node: u32,
    stock: String,
    inner: Option<u32>,
) -> Result<String, AppError> {
    run(&state, move |api| {
        api.film_tile(photo_id, node, inner, &stock)
    })
    .await
}

/// `node_thumbnails(photo_id)` (`docs/23` sections 5.7 and 9): asks for the thumbnails of every node of
/// the photo. Answers `null` at once; the pictures that changed arrive as a `node_thumbnails_ready`
/// event, each the address of a PNG on the `ym-frame` scheme.
#[tauri::command]
#[specta::specta]
pub async fn node_thumbnails(
    state: State<'_, AppState>,
    photo_id: PhotoId,
) -> Result<(), AppError> {
    run(&state, move |api| {
        api.node_thumbnails(photo_id);
        Ok(())
    })
    .await
}

/// `looks_import(path, input)`: a zip, a folder or a `.cube` file.
#[tauri::command]
#[specta::specta]
pub async fn looks_import(
    state: State<'_, AppState>,
    path: String,
    input: Option<LookInput>,
) -> Result<LooksImportResult, AppError> {
    run(&state, move |api| api.looks_import(&path, input)).await
}

/// `looks_recognise(path)`: what a zip, a folder or a `.cube` file is. Never fails.
#[tauri::command]
#[specta::specta]
pub async fn looks_recognise(
    state: State<'_, AppState>,
    path: String,
) -> Result<SourceRecognition, AppError> {
    run(&state, move |api| Ok(api.looks_recognise(&path))).await
}

/// `looks_watch_downloads(enabled)`: starts or stops the Downloads watcher.
#[tauri::command]
#[specta::specta]
pub async fn looks_watch_downloads(
    state: State<'_, AppState>,
    enabled: bool,
) -> Result<WatchStatus, AppError> {
    run(&state, move |api| Ok(api.looks_watch_downloads(enabled))).await
}

/// `looks_set_default(id)`.
#[tauri::command]
#[specta::specta]
pub async fn looks_set_default(state: State<'_, AppState>, id: LookId) -> Result<(), AppError> {
    run(&state, move |api| api.looks_set_default(&id)).await
}

/// `looks_remove(id)`.
#[tauri::command]
#[specta::specta]
pub async fn looks_remove(state: State<'_, AppState>, id: LookId) -> Result<(), AppError> {
    run(&state, move |api| api.looks_remove(&id)).await
}

// --- Export -----------------------------------------------------------------------------------

/// `export_estimate(job)`: bytes and seconds.
#[tauri::command]
#[specta::specta]
pub async fn export_estimate(
    state: State<'_, AppState>,
    job: ExportJob,
) -> Result<ExportEstimate, AppError> {
    run(&state, move |api| api.export_estimate(&job)).await
}

/// `export_start(job)`: queues a job; progress arrives as `export_progress`.
#[tauri::command]
#[specta::specta]
pub async fn export_start(
    state: State<'_, AppState>,
    job: ExportJob,
) -> Result<ExportJobId, AppError> {
    run(&state, move |api| api.export_start(&job)).await
}

/// `export_cancel(job_id)`: stops after the current tile and deletes the partial file.
#[tauri::command]
#[specta::specta]
pub async fn export_cancel(
    state: State<'_, AppState>,
    job_id: ExportJobId,
) -> Result<(), AppError> {
    run(&state, move |api| {
        api.export_cancel(job_id);
        Ok(())
    })
    .await
}

/// `cli_preview(job)`: the `ym render …` command for a job.
#[tauri::command]
#[specta::specta]
pub async fn cli_preview(state: State<'_, AppState>, job: ExportJob) -> Result<String, AppError> {
    run(&state, move |api| api.cli_preview(&job)).await
}

/// `export_busy()` (addition): an export is queued or running. "Update ready" waits while it is.
#[tauri::command]
#[specta::specta]
pub async fn export_busy(state: State<'_, AppState>) -> Result<bool, AppError> {
    run(&state, |api| Ok(api.export_busy())).await
}

/// `restart_app()` (addition): restarts into the update that was installed ("Update ready"). Refused
/// with "An export is still running. Restart after it finishes." while an export is queued or
/// running; the webview's own check is a courtesy, this is the guard (`AppApi::begin_restart`).
/// Does not return when it works: the process is replaced.
#[tauri::command]
#[specta::specta]
pub async fn restart_app(app: AppHandle, state: State<'_, AppState>) -> Result<(), AppError> {
    run(&state, |api| api.begin_restart()).await?;
    app.restart()
}

/// `thumbnails()` (addition): the address of the thumbnail of every photo that has one, so that a
/// webview that reloaded can show the filmstrip again.
#[tauri::command]
#[specta::specta]
pub async fn thumbnails(state: State<'_, AppState>) -> Result<Vec<ThumbnailReady>, AppError> {
    run(&state, |api| Ok(api.thumbnails_now())).await
}

/// `thumbnails_in_view(photo_ids)` (`docs/26` H-11): the filmstrip shows these photos. Answers with the
/// address of the thumbnail the shell holds for each of them; the ones it let go of to keep its byte
/// budget are made again and arrive as `thumbnail_ready`.
#[tauri::command]
#[specta::specta]
pub async fn thumbnails_in_view(
    state: State<'_, AppState>,
    photo_ids: Vec<PhotoId>,
) -> Result<Vec<ThumbnailReady>, AppError> {
    run(&state, move |api| Ok(api.thumbnails_in_view(&photo_ids))).await
}

// --- The system -------------------------------------------------------------------------------

/// `choose_folder(start)`: the system's folder chooser. `null` when cancelled.
#[tauri::command]
#[specta::specta]
pub async fn choose_folder(
    app: AppHandle,
    state: State<'_, AppState>,
    start: Option<String>,
) -> Result<Option<String>, AppError> {
    run(&state, move |_api| {
        let mut dialog = app.dialog().file().set_title("Choose a folder");
        if let Some(dir) = start.map(PathBuf::from).filter(|d| d.is_dir()) {
            dialog = dialog.set_directory(dir);
        }
        Ok(dialog
            .blocking_pick_folder()
            .and_then(|p| p.into_path().ok())
            .map(|p| p.to_string_lossy().into_owned()))
    })
    .await
}

/// `choose_look_files()`: the system's file chooser for zips, `.cube` files and ARRI Look Files
/// (`.alf4`, `.alf4c`, `.aml`). `null` when cancelled.
#[tauri::command]
#[specta::specta]
pub async fn choose_look_files(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<Option<Vec<String>>, AppError> {
    run(&state, move |api| {
        let start = api
            .preferences_get()?
            .last_used_folders
            .looks_import
            .map(PathBuf::from)
            .filter(|d| d.is_dir());
        let mut dialog = app
            .dialog()
            .file()
            .set_title("Choose look files")
            .add_filter(
                "ARRI packages, look files and LUTs",
                &["zip", "cube", "alf4", "alf4c", "aml"],
            );
        if let Some(dir) = start {
            dialog = dialog.set_directory(dir);
        }
        let paths: Vec<String> = dialog
            .blocking_pick_files()
            .unwrap_or_default()
            .into_iter()
            .filter_map(|p| p.into_path().ok())
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        Ok((!paths.is_empty()).then_some(paths))
    })
    .await
}

/// `open_url(url)`: opens a page of arri.com or github.com in the system browser.
#[tauri::command]
#[specta::specta]
pub async fn open_url(url: String) -> Result<(), AppError> {
    tauri::async_runtime::spawn_blocking(move || system::open_url(&url))
        .await
        .map_err(AppError::internal)?
}

/// `reveal_in_finder(path)`: shows a file or folder in Finder.
#[tauri::command]
#[specta::specta]
pub async fn reveal_in_finder(path: String) -> Result<(), AppError> {
    tauri::async_runtime::spawn_blocking(move || system::reveal_in_finder(&wire::path_of(&path)))
        .await
        .map_err(AppError::internal)?
}

/// `trash_path(path)`: moves a downloaded zip to the Trash, recoverable.
#[tauri::command]
#[specta::specta]
pub async fn trash_path(path: String) -> Result<(), AppError> {
    tauri::async_runtime::spawn_blocking(move || system::trash_path(&wire::path_of(&path)))
        .await
        .map_err(AppError::internal)?
}

// --- Preferences, About and the command-line tool ---------------------------------------------

/// `preferences_get()`.
#[tauri::command]
#[specta::specta]
pub async fn preferences_get(state: State<'_, AppState>) -> Result<Preferences, AppError> {
    run(&state, |api| api.preferences_get()).await
}

/// `preferences_set(patch)`: applies a patch and returns the new preferences.
#[tauri::command]
#[specta::specta]
pub async fn preferences_set(
    state: State<'_, AppState>,
    patch: PreferencesPatch,
) -> Result<Preferences, AppError> {
    run(&state, move |api| api.preferences_set(&patch)).await
}

/// `auto_status()` (`docs/22` sections 11 and 12.6; it replaces `apple_auto_status()`): the four
/// providers and which one grades now. The core refreshes every provider's availability in the
/// background and answers what it has cached, so this never waits for a program. Only Preferences
/// opening asks for it: it makes `agy` check its sign-in, which contacts its service.
#[tauri::command]
#[specta::specta]
pub async fn auto_status(state: State<'_, AppState>) -> Result<AutoStatus, AppError> {
    run(&state, |api| api.auto_status()).await
}

/// `auto_status_cached()` (`docs/22` sections 3.3 and 12.6): the same status as each provider last
/// said it, and no program is asked to check anything. The webview reads it after a change of the
/// choice, the consent or the instructions and on `auto_status_changed`.
#[tauri::command]
#[specta::specta]
pub async fn auto_status_cached(state: State<'_, AppState>) -> Result<AutoStatus, AppError> {
    run(&state, |api| api.auto_status_cached()).await
}

/// `install_cli_link()`: the "Install Command-Line Tool…" menu item.
#[tauri::command]
#[specta::specta]
pub async fn install_cli_link(state: State<'_, AppState>) -> Result<CliLinkResult, AppError> {
    run(&state, |api| api.install_cli_link()).await
}

/// `cli_link_status()`.
#[tauri::command]
#[specta::specta]
pub async fn cli_link_status(state: State<'_, AppState>) -> Result<CliLinkStatus, AppError> {
    run(&state, |api| Ok(api.cli_link_status())).await
}

/// `app_info()`: version numbers for About.
#[tauri::command]
#[specta::specta]
pub async fn app_info(state: State<'_, AppState>) -> Result<AppInfo, AppError> {
    run(&state, |api| Ok(api.app_info())).await
}

/// `display_options()`: the system's Reduce Transparency, Reduce Motion and Increase Contrast settings (`docs/28` A-P12). It does not
/// need the core, so it answers even when the application could not start. A synchronous command runs on the main thread, where
/// AppKit is read; off macOS it answers all false.
#[tauri::command]
#[specta::specta]
pub fn display_options() -> wire::DisplayOptions {
    crate::a11y::read()
}

// --- The registry -----------------------------------------------------------------------------

/// Builds the typed command and event registry shared by the app and the TypeScript bindings.
///
/// Add every new command to [`collect_commands!`] and every new event to [`collect_events!`] so its
/// TypeScript signature is generated; `bindings::tests::the_bindings_are_up_to_date` fails until
/// `src/api/bindings.ts` is regenerated.
#[must_use]
pub fn builder() -> Builder<tauri::Wry> {
    Builder::<tauri::Wry>::new()
        .error_handling(tauri_specta::ErrorHandlingMode::Throw)
        .disable_serde_phases()
        .commands(collect_commands![
            open_paths,
            open_dialog,
            cancel_open,
            session_state,
            close_session,
            set_current,
            set_picked,
            remove_photos,
            restore_photos,
            get_settings,
            update_settings,
            perf_report,
            apply_look,
            rerun_auto,
            copy_settings,
            ungroup_nodes,
            paste_settings,
            set_menu_state,
            histogram,
            chroma_scatter,
            suggest_crop,
            solve_perspective,
            perspective_patch,
            viewport_info,
            viewport_set_rect,
            viewport_set_crop,
            viewport_input,
            viewport_set_mode,
            set_before,
            sample_pixel,
            sample_chroma,
            viewport_map_points,
            mask_kinds,
            mask_find,
            sample_depth,
            focus_plane,
            retry_depth,
            retry_surface,
            prepare_removals,
            retry_removals,
            relight_surface_depth,
            face_state,
            face_crop,
            reference_choose_file,
            reference_choose_photo,
            clear_reference,
            start_grade,
            cancel_grade,
            grade_rounds,
            use_grade_round,
            grade_consent_set,
            lens_list,
            looks_list,
            look_thumbnail,
            album_open,
            album_save,
            album_state,
            presets_list,
            preset_inspect,
            preset_save,
            preset_update,
            preset_rename,
            preset_apply,
            preset_remove,
            preset_remove_file,
            preset_export,
            presets_import_dialog,
            preset_choose_export,
            presets_import,
            preset_reveal,
            preset_thumbnail,
            film_catalogue,
            film_tile,
            node_thumbnails,
            looks_import,
            looks_recognise,
            looks_watch_downloads,
            looks_set_default,
            looks_remove,
            export_estimate,
            export_start,
            export_cancel,
            cli_preview,
            export_busy,
            restart_app,
            thumbnails,
            thumbnails_in_view,
            choose_folder,
            choose_look_files,
            open_url,
            reveal_in_finder,
            trash_path,
            preferences_get,
            preferences_set,
            auto_status,
            auto_status_cached,
            install_cli_link,
            cli_link_status,
            app_info,
            display_options,
        ])
        .events(collect_events![
            wire::PhotoProgress,
            wire::ThumbnailReady,
            wire::NodeThumbnailsReady,
            wire::RenderStats,
            wire::ExportProgress,
            wire::LooksChanged,
            wire::PresetsChanged,
            wire::AlbumChanged,
            wire::AutoStatusChanged,
            wire::UpdateState,
            wire::ErrorEvent,
            wire::LooksImportProgress,
            wire::OpenProgress,
            wire::DownloadFound,
            wire::MenuActionEvent,
            wire::SettingsChanged,
            wire::ExportBusy,
            wire::ViewportBusy,
            wire::ViewportFrame,
            wire::ObjectState,
            wire::VisionState,
            wire::DepthState,
            wire::SurfaceState,
            wire::RemovalState,
            wire::FaceState,
            wire::GradeProgress,
            wire::GradeRoundEvent,
            wire::GradeEnded,
            wire::MemoryNotice,
            wire::DisplayOptions,
        ])
        .typ::<ErrorScope>()
}

#[cfg(test)]
mod tests {
    //! The commands through Tauri's own IPC handler (mock runtime, no webview): the argument names
    //! `src/api.ts` sends, the shapes that come back, and the error that every command gives when
    //! the application could not start.

    use serde_json::{Value, json};
    use tauri::WebviewWindow;
    use tauri::ipc::{CallbackFn, InvokeBody};
    use tauri::test::{
        INVOKE_KEY, MockRuntime, get_ipc_response, mock_builder, mock_context, noop_assets,
    };
    use tauri::webview::InvokeRequest;

    use super::*;
    use crate::testing::{Harness, wait_until};

    fn app_with(state: AppState) -> (tauri::App<MockRuntime>, WebviewWindow<MockRuntime>) {
        let app = mock_builder()
            .invoke_handler(tauri::generate_handler![
                open_paths,
                session_state,
                close_session,
                set_current,
                get_settings,
                update_settings,
                copy_settings,
                paste_settings,
                viewport_info,
                viewport_set_rect,
                viewport_set_crop,
                viewport_map_points,
                mask_kinds,
                mask_find,
                sample_depth,
                focus_plane,
                retry_depth,
                retry_surface,
                prepare_removals,
                retry_removals,
                relight_surface_depth,
                face_state,
                export_busy,
                node_thumbnails,
                looks_recognise,
                preferences_get,
                auto_status,
                auto_status_cached,
                app_info,
                display_options,
            ])
            .manage(state)
            .build(mock_context(noop_assets()))
            .expect("the mock app");
        let window = tauri::WebviewWindowBuilder::new(&app, "main", Default::default())
            .build()
            .expect("a mock window");
        (app, window)
    }

    /// `set_menu_state` must not be `async`: an `async` command runs on a
    /// worker thread of its own, so two quick calls could overtake each other and leave the Edit
    /// menu half switched. An `async fn` returns a future, so this does not compile if the command
    /// becomes one.
    #[test]
    fn the_menu_state_command_runs_on_the_main_thread_in_order() {
        fn assert_sync<F: Fn(AppHandle, MenuState) -> Result<(), AppError>>(_: F) {}
        assert_sync(set_menu_state);
    }

    /// One provider of `auto_status` as the webview reads it (`docs/22` section 12.6): no model and no
    /// program version, and a consent that only the two programs lack until it is given.
    fn provider_json(
        id: &str,
        state: &str,
        reason: Option<&str>,
        listed: bool,
        selectable: bool,
    ) -> Value {
        json!({
            "provider": id, "state": state, "reason": reason, "info": null, "tool_version": null,
            "consent": !matches!(id, "claude" | "agy"), "experimental": id == "agy",
            "listed": listed, "selectable": selectable
        })
    }

    fn call(window: &WebviewWindow<MockRuntime>, cmd: &str, args: Value) -> Result<Value, Value> {
        get_ipc_response(
            window,
            InvokeRequest {
                cmd: cmd.into(),
                callback: CallbackFn(0),
                error: CallbackFn(1),
                url: "tauri://localhost/".parse().expect("url"),
                body: InvokeBody::Json(args),
                headers: Default::default(),
                invoke_key: INVOKE_KEY.to_string(),
            },
        )
        .map(|body| body.deserialize::<Value>().expect("json"))
    }

    #[test]
    fn commands_take_the_arguments_of_api_ts_and_answer_in_the_shapes_of_types_ts() {
        let h = Harness::new();
        let (_app, window) = app_with(AppState::ready(h.api.clone()));
        let empty = call(&window, "session_state", json!({})).expect("session_state");
        assert_eq!(
            empty,
            json!({ "folder_name": null, "photos": [], "current_index": null, "picked": [], "default_export_folder": null, "opened": null, "album": null })
        );
        assert_eq!(
            call(&window, "viewport_info", json!({})),
            Ok(json!({ "backend": "fallback" }))
        );
        assert_eq!(call(&window, "export_busy", json!({})), Ok(json!(false)));
        // The cell: a rectangle in CSS pixels and the device scale, as `PhotoCell` reports it.
        assert_eq!(
            call(
                &window,
                "viewport_set_rect",
                json!({ "rect": { "x": 1, "y": 2, "width": 300, "height": 200, "scale": 2 } })
            ),
            Ok(json!(null))
        );
        assert!(
            call(&window, "viewport_set_rect", json!({ "rect": { "x": 1 } })).is_err(),
            "a rectangle without a size is refused before the handler runs"
        );
        // The kinds of mask this machine makes, and points mapped between the photo and the cell: with no photo
        // shown nothing has a place; the side is `photo` or `cell`.
        // The list is the core's own (`ym_core::settings::mask_kinds_with`, by the kinds' wire names), so a kind that a
        // later task makes does not leave this expectation stale; Object is in it where the SAM weights are.
        let object = ym_core::pipeline::ObjectModel::probe(
            &ym_core::data_dir::find_data_dir().expect("the data folder"),
        )
        .is_some();
        // Subject and People follow the Vision probe; the harness's app has no provider, which is a computer that cannot make them.
        // Depth follows its own weights (`data/models/depth`).
        let depth = ym_core::pipeline::DepthModel::probe(
            &ym_core::data_dir::find_data_dir().expect("the data folder"),
        )
        .is_some();
        let kinds: Vec<&str> = ym_core::settings::mask_kinds_with(
            ym_core::settings::MaskSupport::new(
                object,
                ym_core::vision::VisionSupport::none_here(),
            )
            .with_depth(depth),
        )
        .into_iter()
        .map(|k| k.name())
        .collect();
        assert!(!kinds.is_empty());
        assert_eq!(call(&window, "mask_kinds", json!({})), Ok(json!(kinds)));
        assert_eq!(
            call(
                &window,
                "viewport_map_points",
                json!({ "points": [[0.5, 0.5], [0.1, 0.2]], "from": "photo" })
            ),
            Ok(json!([null, null]))
        );
        assert!(
            call(
                &window,
                "viewport_map_points",
                json!({ "points": [[0.5, 0.5]], "from": "sideways" })
            )
            .is_err(),
            "a side that is neither photo nor cell is refused before the handler runs"
        );
        assert_eq!(
            call(&window, "app_info", json!({})).expect("app_info")["version"].as_str(),
            Some(ym_core::version::app_version())
        );

        crate::testing::write_arw(h.photos.path(), "DSC00001.ARW", 1);
        let opened = call(
            &window,
            "open_paths",
            json!({ "paths": [h.photos.path().to_string_lossy()] }),
        )
        .expect("open_paths");
        let id = opened["photos"][0]["id"].as_u64().expect("an id");
        assert_eq!(
            opened["photos"][0]["camera"]["match_kind"],
            json!({ "kind": "exact" })
        );
        wait_until("development", || {
            call(&window, "session_state", json!({}))
                .is_ok_and(|s| s["photos"][0]["status"] == json!({ "kind": "ready" }))
        });

        // `photoId` on the wire is `photo_id` in Rust.
        let settings =
            call(&window, "get_settings", json!({ "photoId": id })).expect("get_settings");
        assert_eq!(settings["photo_id"], json!(id));
        // The node thumbnails are asked for with `photoId` and answered with `null` at once; the pictures
        // come as the `node_thumbnails_ready` event.
        assert_eq!(
            call(&window, "node_thumbnails", json!({ "photoId": id })),
            Ok(json!(null))
        );
        assert!(
            call(&window, "node_thumbnails", json!({})).is_err(),
            "a request without a photo is refused before the handler runs"
        );
        // The settings are the graph: the Input first, Main, the Output last.
        let input = |r: &serde_json::Value| r["settings"]["nodes"]["items"][0].clone();
        let main = |r: &serde_json::Value| r["settings"]["nodes"]["items"][1].clone();
        assert_eq!(input(&settings)["id"], json!("input"));
        assert_eq!(input(&settings)["exposure"], json!({ "kind": "auto" }));
        assert_eq!(main(&settings)["id"], json!(1));
        assert_eq!(settings["auto"]["input"]["exposure"], json!(true));
        let updated = call(
            &window,
            "update_settings",
            json!({ "photoId": id, "patch": { "nodes": { "input": { "exposure": { "kind": "manual", "ev": 0.25 }, "crop": null } } } }),
        )
        .expect("update_settings");
        assert_eq!(
            input(&updated)["exposure"],
            json!({ "kind": "manual", "ev": 0.25 })
        );
        assert_eq!(updated["values"]["input"]["exposure_ev"], json!(0.25));
        assert_eq!(input(&updated)["orientation"], json!(0));
        // A flat patch of Yellowmoon 0.1 is refused.
        assert!(
            call(
                &window,
                "update_settings",
                json!({ "photoId": id, "patch": { "exposure": { "kind": "auto" } } }),
            )
            .is_err()
        );

        // Copy and paste: the patch leaves out the crop, the orientation and the white pick, and a
        // paste answers with one undo step per photo and the photos it left out.
        let copied =
            call(&window, "copy_settings", json!({ "photoId": id })).expect("copy_settings");
        assert_eq!(
            copied["nodes"]["input"]["exposure"],
            json!({ "kind": "manual", "ev": 0.25 }),
            "a manual exposure is copied as it is"
        );
        for left_out in ["crop", "orientation", "white_pick"] {
            assert!(
                copied["nodes"]["input"].get(left_out).is_none(),
                "{left_out} is not copied"
            );
        }
        assert_eq!(
            copied["nodes"]["input"]["white_balance"],
            json!({ "kind": "auto" })
        );
        // The copy holds the whole graph: every node, the links, nothing to remove.
        assert!(copied["nodes"]["1"]["grade"].is_object());
        assert!(copied["nodes"]["output"]["look"].is_string());
        assert_eq!(copied["links"].as_array().map(Vec::len), Some(2));
        assert!(copied.get("remove").is_none());
        // Contrast is Auto or a manual value (`docs/19` section 5); the step says which.
        let pasted = call(
            &window,
            "paste_settings",
            json!({ "photoIds": [id, 9999], "patch": { "nodes": { "1": { "grade": { "contrast": { "kind": "manual", "value": 33 } } } } } }),
        )
        .expect("paste_settings");
        assert_eq!(pasted["skipped"], json!([9999]));
        assert_eq!(pasted["pasted"][0]["id"], json!(id));
        assert_eq!(
            pasted["pasted"][0]["before"],
            json!({ "nodes": { "1": { "grade": { "contrast": { "kind": "auto" } } } } })
        );
        assert_eq!(
            pasted["pasted"][0]["after"],
            json!({ "nodes": { "1": { "grade": { "contrast": { "kind": "manual", "value": 33.0 } } } } })
        );
        // The older plain number still reads: 0 is Auto, any other number Manual.
        let plain = call(
            &window,
            "update_settings",
            json!({ "photoId": id, "patch": { "nodes": { "1": { "grade": { "contrast": 0, "saturation": -12 } } } } }),
        )
        .expect("a plain number");
        assert_eq!(main(&plain)["grade"]["contrast"], json!({ "kind": "auto" }));
        assert_eq!(
            main(&plain)["grade"]["saturation"],
            json!({ "kind": "manual", "value": -12.0 })
        );
        assert_eq!(plain["auto"]["main"]["contrast"], json!(true));
        assert_eq!(plain["auto"]["main"]["saturation"], json!(false));
        assert_eq!(plain["values"]["main"]["grade"]["saturation"], json!(-12.0));
        // Without an advisor Apple Auto is off: the rule's 0, and the photo says so.
        assert_eq!(plain["estimates"]["main"]["contrast"], json!(0.0));
        assert_eq!(plain["estimates"]["source"], json!("rule"));
        assert_eq!(plain["estimates"]["apple"], json!({ "state": "off" }));
        let status = call(&window, "auto_status", json!({})).expect("auto_status");
        // The cached read has the same shape and, with nothing changed, the same content.
        assert_eq!(
            call(&window, "auto_status_cached", json!({})).expect("auto_status_cached"),
            status
        );
        assert_eq!(
            status,
            json!({
                "providers": [
                    provider_json("yellowmoon", "available", None, true, true),
                    provider_json("apple", "not_installed", Some("not_installed"), false, false),
                    provider_json("claude", "not_installed", Some("not_installed"), false, false),
                    provider_json("agy", "not_installed", Some("not_installed"), false, false),
                ],
                "preference": "apple", "chosen": "apple", "effective": "yellowmoon",
                "active": false, "visible": false,
                "consent": { "claude": false, "agy": false },
                "table": 2,
                "instructions": "default",
                "instructions_sha256": ym_core::apple_auto::InstructionsId::default().instructions_sha256,
                "own_instructions": "",
                "default_instructions": ym_core::apple_auto::DEFAULT_INSTRUCTIONS,
                "instructions_max_chars": 2000
            })
        );
        let err = call(&window, "copy_settings", json!({ "photoId": 9999 })).expect_err("unknown");
        assert_eq!(err["scope"], json!("open"));
        assert!(
            call(
                &window,
                "paste_settings",
                json!({ "photo_ids": [id], "patch": {} })
            )
            .is_err(),
            "the wire name is camelCase"
        );

        // An error is `{ scope, message }`.
        let err =
            call(&window, "set_current", json!({ "photoId": 9999 })).expect_err("unknown photo");
        assert_eq!(err["scope"], json!("open"));
        let err =
            call(&window, "get_settings", json!({ "photoId": 9999 })).expect_err("unknown photo");
        assert_eq!(err["scope"], json!("open"));
        assert!(
            err["message"]
                .as_str()
                .expect("message")
                .contains("isn't in the session")
        );
        // A rejected argument is rejected before the handler runs.
        assert!(
            call(&window, "get_settings", json!({ "photo_id": id })).is_err(),
            "the wire name is camelCase"
        );

        // looks_recognise never rejects.
        let seen = call(
            &window,
            "looks_recognise",
            json!({ "path": "/nowhere/Gone.zip" }),
        )
        .expect("recognise");
        assert_eq!(seen["recognition"]["kind"], json!("missing"));
        assert_eq!(seen["source"], json!("zip"));
        let prefs = call(&window, "preferences_get", json!({})).expect("prefs");
        assert!(prefs["export_defaults"]["bit_depth"].is_number());
        // Who grades and whether the person agreed (`docs/22` section 12.6); the old switch is gone.
        assert_eq!(prefs["auto_provider"], json!("apple"));
        assert_eq!(
            prefs["auto_consent"],
            json!({ "claude": false, "agy": false })
        );
        assert!(prefs.get("apple_auto").is_none());
        assert_eq!(
            call(&window, "app_info", json!({})).expect("app_info")["os"],
            json!(std::env::consts::OS)
        );
        call(&window, "close_session", json!({})).expect("close");
        assert_eq!(
            call(&window, "session_state", json!({})).expect("state")["photos"],
            json!([])
        );
    }

    #[test]
    fn display_options_answers_without_the_core() {
        let reason = AppError::new(
            ErrorScope::App,
            "Yellowmoon's data folder is missing. Reinstall the app.",
        );
        let (_app, window) = app_with(AppState::failed(reason));
        assert_eq!(
            call(&window, "display_options", json!({})).expect("display_options"),
            serde_json::to_value(crate::a11y::read()).expect("serialise")
        );
    }

    #[test]
    fn an_application_that_could_not_start_answers_every_command_with_the_reason() {
        let reason = AppError::new(
            ErrorScope::App,
            "Yellowmoon's data folder is missing. Reinstall the app.",
        );
        let (_app, window) = app_with(AppState::failed(reason.clone()));
        for cmd in [
            "session_state",
            "preferences_get",
            "auto_status",
            "auto_status_cached",
            "app_info",
            "export_busy",
        ] {
            let err = call(&window, cmd, json!({})).expect_err(cmd);
            assert_eq!(
                err,
                json!({ "scope": "app", "message": reason.message }),
                "{cmd}"
            );
        }
    }
}
