# User Guide

[English](USER_GUIDE.md) | [한국어](USER_GUIDE.ko.md)

**Version:** 0.2.10

## 1. Purpose and Safety

Pedicle Screw Simulator is a research and education desktop application for reviewing CT data, segmenting vertebrae, planning pedicle screws, and inspecting screw-aligned MPR images.

> This software is not a certified medical device. Do not use it as the sole basis for diagnosis, surgery, navigation, or patient care. A qualified clinician must independently verify every result.

Do not publish clinical DICOM files or identifying screenshots. See [Local DICOM Data](../data/README.md).

## 2. Requirements

- Python 3.12
- macOS, Linux, or Windows for the provided launcher scripts
- Display area of at least 1280×760
- Sufficient RAM for the CT volume
- Optional CUDA-capable NVIDIA GPU for faster TotalSegmentator inference

Standalone builds are provided for Apple Silicon macOS and Windows x64. Intel macOS is not supported.

## 3. Install and Launch

```bash
git clone https://github.com/grotyx/pedicle-screw-simulator.git
cd pedicle-screw-simulator
./scripts/run_app.sh
```

On Windows, use the PowerShell launcher instead:

```powershell
git clone https://github.com/grotyx/pedicle-screw-simulator.git
cd pedicle-screw-simulator
powershell -ExecutionPolicy Bypass -File scripts\run_app.ps1
```

Optional TotalSegmentator installation:

```bash
./scripts/run_app.sh --with-totalseg
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_app.ps1 --with-totalseg
```

Maintenance commands:

```bash
./scripts/run_app.sh --check
./scripts/run_app.sh --test
./scripts/run_app.sh --setup-only
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_app.ps1 --check
powershell -ExecutionPolicy Bypass -File scripts\run_app.ps1 --test
```

### Standalone macOS and Windows packages

Standalone packages include Python. On Windows 10 or 11, run the one-file web installer
(`…-Windows-x64-WebSetup.exe`). It shows the download size (about 4.5 GB), checks free
space for the download and installation, and installs the latest release. It installs
per user without an administrator prompt and adds RadWright Screw to the Start menu.

To install offline, keep `…-Setup.exe` and its `.bin` files together and run the EXE.
For the portable ZIP, extract the complete folder and keep `_internal` beside the
executable. On macOS, extract the archive and run the `.app`.

**Updates (web or offline Windows install).** About eight seconds after start-up the app checks for
a newer version and asks before downloading. Only the parts that changed are fetched: an
update that touches only the application is about 90 MB, while the 4 GB CUDA
runtime is downloaded again only when it changes. The update installs when you close the
app (or choose **Restart now**); if anything fails, the previous version is put back.
**Help > Check for Updates...** checks on demand. The portable ZIP and source installs do
not update themselves.

The standalone package includes TotalSegmentator, PyTorch, and nnU-Net. The Windows installer includes the models for the default Spine Only segmentation, so it runs without a download. The Total task and Fast quality download their open model weights on first use and later runs reuse the local cache. See [Desktop Build Guide](BUILDING_DESKTOP.md).

## 4. Workspace

The Planning workspace contains:

- **Step rail:** a vertical column at the left edge with four steps, ① Study, ② Segment, ③ Plan, and ④ Review, that navigate the right-hand panel (see below) — it does not run any action itself
- **Main view and three thumbnails:** one large main view (3D by default) with the other three views as small thumbnails underneath it; the enlarge button on a thumbnail swaps it into the main view (see "The main view and thumbnails")
- **Axial, Sagittal, Coronal MPR:** synchronized CT sections with crosshairs, segmentation, measurements, and screw overlays
- **3D viewport:** CT volume, vertebral meshes, screws, and optional MPR planes — while **Screw MPR** is active these are the screw-aligned planes instead of the standard axial/sagittal/coronal ones (see 5.8); its header carries a **Vertebrae / Full CT** toggle (see 5.2)
- **Right-hand step panel:** one page per step-rail step — Study, Segment, Plan, Review — each opening with a header, described page by page below
- **Tool palette:** a small vertical column outside the left edge of the views, detachable by its grip: Select, Add Screw, Distance, Angle, Screw MPR, and the fit buttons
- **Top toolbar:** **Open DICOM** on the left; on the right a study chip with the voxel spacing and a **RESEARCH USE ONLY** badge

### Step rail

The rail at the left edge lists "① Study, ② Segment, ③ Plan, ④ Review" from top to bottom, each with its number above its name. Clicking a step shows that step's page in the right-hand panel; every step is always clickable, since every page is reachable whatever the study's state — the rail only navigates, it does not run Open DICOM, Run Auto Segmentation, or Plan Screws itself (those buttons live on their own pages, described below).

A finished step shows a check mark ("✓ Study"). The next thing to do is highlighted as the primary action so the rail always points at what to do next, and a marker on the currently shown step's button tracks which page is on screen right now (independent of which step is "next"). Hovering a step shows a tooltip describing what to do there, or what still blocks it.

| Step | Counts as done when | Tooltip |
|---|---|---|
| ① Study | A DICOM study is loaded | "Study loaded — open another one here", or "Open a DICOM series folder" |
| ② Segment | A TotalSegmentator mask exists (a threshold fallback does not count) | "Run TotalSegmentator on the loaded study", or "Open a DICOM series first" |
| ③ Plan | An automatically planned screw exists | "Plan screws for the selected vertebral levels", "Select vertebral levels in the Plan step", or "Run segmentation first" |
| ④ Review | At least one screw exists and every screw is marked **✓ Reviewed** (see 5.9) | "Review the screws level by level", or "Plan or place screws first" |

Moving, resizing or re-grading a screw clears its mark, which reopens ④. A manually placed screw does not count toward ③; deleting the automatic screws reopens it. A later step never shows done while an earlier one is not. Loading a new study resets the whole rail and switches the panel to the Segment page; a TotalSegmentator run that finds vertebra labels switches it to the Plan page; selecting a screw (from the list, an MPR view, or 3D) or turning on Screw MPR switches it to the Review page — only turning Screw MPR *on* does that: once it is on, the panel stays on whatever page you switch to, and turning it off again does not itself switch pages.

### The right-hand panel, page by page

Every page opens with a header: a small "Step N of 4" line, the page title, and a one-line hint. The titles are "Load a study" (Study), "Segment vertebrae" (Segment), "Plan screws" (Plan), and "Review screws" (Review).

- **Study:** the **Open DICOM…** button, the **Study** info section, then the collapsed **Window/Level** (window/level sliders and Bone/Soft Tissue presets) and **3D Rendering** (transfer-function preset and opacity) sections.
- **Segment:** the **Segmentation** group (**Run Auto Segmentation**, **Refine boundaries against CT**, the status line, and the isolate/restore button — see 5.2) and a hint about the automatic isolation and the 3D header toggle.
- **Plan:** the **Planning** group, holding **Levels to plan (also shown in 3D)** at the top (the level checkboxes and their **All**/**Clear** buttons, see 5.3), then the mode combo, a review notice, **Plan Screws**, status, and **Clear All Screws** — then the **Insert at crosshair: Left / Right** buttons (see 7), followed by the collapsed **Planning parameters** and **Manual Screw Defaults** sections.
- **Review:** starts with the **Construct** map (see "The construct map" below), then the selected screw's key numbers with its **✓ Reviewed** button and warning line, then the per-level screw list, which takes most of the page (see 5.9/5.10 for its layout, and 6 for editing); **Measurements** are collapsed at the bottom (see 7).

### 3D header: Vertebrae / Full CT

The 3D viewport's header carries a two-state **Vertebrae / Full CT** toggle next to its title. It always reflects what is actually on screen — including after a failed automatic isolation, which snaps it back to Full CT — and it is the only thing that now decides whether the CT volume is visible in 3D (see 5.2).

### The construct map

The **Construct** group at the top of the Review page summarizes the plan level by level. There is one row per vertebral level that has a screw, ordered cranial to caudal. Each row reads **Right** | vertebra | **Left**, with Right on the left of the map to match the radiological MPR views. Each screw is a small chip showing its grade and its diameter × length (for example "B  6.5×45"); a reviewed screw adds a "✓" and a thin outline (see 5.9); a dashed empty cell means that side has no screw at that level. Screws placed by hand without a level are listed in a **Manual** row. A screw with no known side appears in the centre column instead of under Right or Left. With no screws the map reads "No screws planned yet".

Click a chip to select that screw; the screw list, the views, and the map's highlighted chip all follow. The map reads the same screws as the list and updates when you add, edit, or delete one. It is a summary aid, not a clinical assessment.

### The main view and thumbnails

In the **Planning** layout one view is large and the other three sit in a row of thumbnails below it. Drag the thin bar between them up or down to resize the two; the size is remembered. The main view is 3D when you open a study. To swap a view into the main view, click the enlarge button (⤢, tooltip "Show in the main view") in its header; the previous main view becomes a thumbnail. Clicking inside a thumbnail keeps its normal meaning (crosshair, picking). While a view is a thumbnail its floating zoom and overlay controls are hidden; they return when it becomes the main view. Double-clicking a header still maximises that pane (see below).

Turning **Screw MPR** on makes the axial view the main view, because the oblique axial is where the screw is edited (in the MPR Focus layout the 2×2 grid stays as it is); turning it off keeps whichever main view you have chosen. Opening a new study returns the main view to 3D and un-maximises any maximised pane; an MPR Focus layout stays MPR Focus.

### Tool palette

Select, Add Screw, Distance, Angle, Screw MPR, Fit MPR, and Fit 3D are grouped in a small vertical palette (Select and Add Screw | Distance and Angle | Screw MPR | Fit MPR and Fit 3D). A highlighted button is the active tool. By default, the palette is attached to a separate strip outside the left edge of the images. Drag its grip (⠿) away from the strip to detach it and float over the views. Drop the grip on the narrow left strip, or double-click the grip, to attach it again. Floating movement is limited to about 30 updates per second. The mode and floating position are remembered across layouts and restarts, including MPR Focus and maximised views. The 3D zoom and fit commands are also in the **View** menu.

### Study chip and research-use badge

The right end of the top toolbar shows a chip with the loaded CT's voxel spacing, for example "CT · 0.39 × 0.39 × 1.00 mm", or "No study loaded". It shows spacing only, never patient information. Next to it, the **RESEARCH USE ONLY** badge is a standing reminder that this is research and education software, not a certified medical device.

### Layouts

Choose a layout from the **View** menu (**Planning Layout** / **MPR Focus Layout**, or the **Layout** selector). Use **Planning** for one large main view with three thumbnails. Use **MPR Focus** for a larger 2×2 review layout; the main view and thumbnails do not apply there.

### Orientation markers

Each MPR pane labels its four edges with the anatomical direction you are looking toward: **A**nterior, **P**osterior, patient **L**eft, patient **R**ight, **S**uperior, **I**nferior. The axial view opens in radiological convention — anterior at the top, patient left on the right of the screen — so a left pedicle appears on the right of the image. A letter followed by an apostrophe means the axis is oblique to the screen and the label is the nearest direction rather than an exact one.

Always confirm the markers against the patient's known laterality before planning. They are derived from the DICOM direction cosines, which a mislabelled or hand-edited series can misstate.

### Maximise a single pane

Double-click a pane's header, or press `Ctrl+M`, to expand the pane you are working in to the full viewing area. The same gesture restores the previous layout. If you swap the main view while a pane is maximised, the pane stays maximised and the restored layout uses the new main view. `Ctrl+M` follows the pane your pointer last worked in, whichever tool is active.

### Themes

The **Theme** selector in the **View** menu offers one light theme (Soft Light) and two dark ones (Graphite Blue, the default, and Graphite Mint). The choice is remembered between sessions. All three use flat colours, and the tool palette and the floating controls over the views (zoom controls, 3D overlays) share one flat, opaque style that follows the theme.

## 5. Standard Planning Workflow

The step rail's four pages (see section 4) roughly follow this section's order: Study is 5.1, Segment is 5.2, and Plan covers 5.3 (levels), 5.4 (proposals), and 5.5 (parameters). Reviewing and editing the resulting proposals follow in 5.8 onward, in the Review page (5.9/5.10), and in section 6.

### 5.1 Open a CT Study

1. On the **Study** page, select **Open DICOM…** (the top toolbar's **Open DICOM** button and the File menu's **Open DICOM Folder**, `Ctrl+O`, still work too).
2. Select a directory containing a DICOM series. The dialog opens in the last folder you loaded.
3. If multiple series are present, choose the intended CT series.
4. Confirm the anatomy and orientation in all MPR views and 3D.
5. If the status bar and the **Study** info show a **Warning** (uneven slice spacing, which usually means missing slices, or a gantry tilt), the load still succeeds but lengths along the scan axis may be wrong or the volume sheared; check the series before relying on measurements.

Loaded volumes are reoriented to LPS (identity direction) before display. An oblique acquisition is resampled onto an identity-direction grid, and the info panel notes "(oblique volume resampled)" when this occurs.

### 5.2 Run Segmentation

1. On the **Segment** page, select **Run Auto Segmentation**.
2. The application automatically probes for a GPU and retries on CPU when necessary. **Device** in Advanced options is a read-only status: **Automatic (not run yet)**, **GPU**, or **CPU fallback**.
3. Wait for vertebral labels and meshes to appear.
4. Review segmentation boundaries before planning.

In standalone builds TotalSegmentator is already included. If its first model download or inference fails, the application produces a threshold fallback and reports the reason. Never assume fallback output is clinically accurate. Source installations can add the AI runtime with `--with-totalseg`.

Segmentation labels are aligned to the normalized CT's identity-LPS grid with nearest-neighbour interpolation before overlays, meshes, isolation, grading, and planning use them. A mask whose foreground cannot overlap the CT is rejected. Planning uses the aligned mask file. The unavailable Guided workspace choice is no longer displayed; Planning remains the workspace.

#### Automatic isolation and the 3D toggle

A successful TotalSegmentator run (one that actually detects vertebra labels) isolates the vertebrae automatically — no button press needed — and switches the panel to the **Plan** step. A threshold fallback never isolates automatically, since it carries no vertebra labels to isolate on; the isolate/restore button on the Segment page stays disabled for it, matching the 3D header toggle.

The status line names the detected range, for example "Segmentation ready · 7 vertebrae detected (T12–S1) · Refined (CT-guided)", followed by the pedicle-model suffix when that optional stage ran (5.11).

Switch between the isolated and full views either with the **Vertebrae / Full CT** toggle on the 3D viewport's header, or with the same button on the Segment page (it reads **Isolate Vertebrae** or **Restore Full Volume** depending on the current state); both controls always agree. The toggle now owns whether the CT volume itself is visible in 3D — checking or unchecking a level in **Levels to plan** (5.3) changes which vertebrae are shown, but no longer hides or shows the CT underneath them in Full CT mode.

#### Refine boundaries against CT

TotalSegmentator infers at about 1.5 mm and its result is upsampled to the CT grid, which on a sub-millimetre study leaves visible stair-steps on every surface. Those steps are not anatomy, and they distort both the 3D rendering and the pedicle isthmus width measured from the mask.

Leave **Refine boundaries against CT** enabled (the default) to re-decide the boundary band against the CT itself: each label is anti-aliased, voxels within 1.5 mm of a surface are re-assigned by bone density, interior holes are filled in 3D, and only the largest connected component of each vertebra is kept. It adds roughly one to two seconds on a 512 × 512 × 292 study and can be cancelled.

The status line reports which mask is in use — `Refined (CT-guided)`, `Refined (anti-alias only)` (the CT-guided step could not run, but the anti-alias pass still smoothed the label), or `Raw mask` — and names any label the refinement declined to change. A refinement that would have altered a label's volume by more than 30 % is rejected and the raw label is kept, on the assumption that such a change is a failure rather than a correction.

Turn the option off when you want the model output exactly as produced, for example when comparing against another tool's mask.

**Replacing or clearing segmentation invalidates measurements from the previous mask.** A replacement recomputes screw grades against the new mask. Pedicle width, the narrow verdict, body/pedicle HU, endplate angle, HU ratios, and their warnings are cleared until measured again. **Clear Overlay** also detaches grading: existing and newly placed screws show **N/A** until segmentation is available. Screw geometry and optimizer provenance remain. Loading a saved plan clears measurements whose source mask cannot be verified; available grading is recomputed against the current segmentation.

Segmentation and automatic planning run one at a time. Wait for completion before starting the other operation. Loading another study, rerunning segmentation, and closing the window remain blocked through result installation. Results queued for an older study or mask are discarded. Mask loading, label inventory, VTK image conversion, optional pedicle-mask resampling, and grader construction run in the background. Colored mesh extraction, isolation, and screw regrading still run during GUI installation and can briefly pause large studies. The spine workflow skips the unused generic whole-mask 3D surface.

### 5.3 Select Vertebral Levels

Use the **Levels to plan** checkboxes on the **Plan** page.

- Checked levels are visible in 3D; since the 3D header toggle owns CT visibility (5.2), unchecking a level does not hide the CT itself in Full CT mode.
- **Plan Screws** uses the same checked levels.
- **All** / **Clear** check or uncheck every detected level at once.

### 5.4 Generate Proposals

On the **Plan** page, select **Plan Screws**. Proposals appear immediately in the screw list and remain editable. **Clear All Screws**, just below it, removes every screw at once. If automatically planned screws already exist on any of the levels being planned, a **Replace planned screws?** confirmation asks before anything starts; choosing **Cancel** changes nothing. The count includes automatic screws you have since adjusted, because they remain automatic screws. After **Replace**, when the new plan finishes successfully (a failed, cancelled or empty run keeps everything), each new screw replaces the earlier automatic screw on the same level and side. Automatic screws on a level or side the new plan skipped are kept, so no side is left bare. Screws you placed by hand, and screws on other levels, are always kept.

Current defaults:

- Length comes from the 25–55 mm catalogue in 5 mm steps. The tip must keep the configured Anterior margin along its own axis. L5 also uses the body depth target described below.
- Preferred diameter is 6.5 mm for S1 and L3–L5, 6.0 mm for L1–L2, and 5.5 mm for T1–T12.
- Automatic diameter is limited to 7.0 mm; manual adjustment is limited to 7.5 mm.

These values are workflow presets, not universal clinical recommendations.

#### Entry point and screw length

Every candidate's head is carried back along the screw's own axis to the last bone its centreline meets — the dorsal cortex where a drill would actually start. On a traditional trajectory this lands the head on the posterior surface at the lateral facet region, the classic junction of the transverse process and the superior articular process. The planner finds this point geometrically on the segmentation mask; **it does not detect the facet or transverse process as anatomical landmarks — always confirm the entry on the MPR before relying on it.**

A candidate is discarded as unreachable when the head still has the same vertebra's bone within 15 mm behind it along the screw axis (for example, under a lamina with an air pocket in between): a real drill would have to pass through that bone first. This is the dorsal-approach rule, and it is the only reachability test the **Optimizer** applies to a candidate head position.

Once the head is seated, the default is the longest catalogue length whose tip still keeps the configured Anterior margin (4.0 mm by default) of bone ahead of it, measured from the tip along the screw's own axis to the anterior vertebral-body cortex — the margin the way a surgeon states it, not clearance measured all around the distal cylinder. The planner keeps one length per trajectory, so the Length weight (5.6) compares trajectories.

For L5, both planning modes trace the seated ray through the estimated vertebral-body region in the segmentation. They target the point 80% of the way from the posterior intersection to the anterior intersection and choose the closest feasible catalogue length. Ties choose the shorter length. If the ray lacks a clear pair of intersections, the planner uses the existing longest-feasible-length rule. All candidates still have to keep the anterior margin.

The **Legacy** planner and the automatic per-side legacy fallback (5.6) move the head and tip only after their own search has chosen and validated a trajectory (entry, target and diameter). They then use the first of three options that breaches no more than that validated screw. The first is the head re-seated on the dorsal cortex along the screw's own axis, considered only if it passes the same 15 mm dorsal-approach test, with the tip extended to the longest catalogue length that still keeps the Anterior margin ahead of it. The second is the original head with the tip extended the same way. The third is the validated screw unchanged. "No more" means less medial breach than the unchanged screw, or the same medial breach and no more breach in total. The validated screw is the fallback for seating. Legacy grades the seated screw for cephalad facet violation. It searches the validated entries and target rays, including shorter catalogue lengths, before stepping down in diameter. **Cortical bone trajectory (CBT)** mode is unaffected: it keeps its own entry landmark (5.7) and selects candidates with its own full-length feasibility test.

On the project's sample study, with the refined mask and the default settings of that release (measured before 0.2.4; its no-breach default can lower these counts), this moved screw count from 12 to 13 (S1-left is now planned), legacy fallbacks from 1 to 0, grades from A 10 / B 2 to A 13, the L5-right medial breach from 1.41 mm to 0 everywhere, and head burial from 5–21 mm to 0–0.2 mm. Lengths (left / right) became L1 35/35, L2 50/45, L3 35/40, L4 40/35, L5 45/35, T12 35/25 mm, where most sides had been 25 mm before (L1, L2, and L4 on the left among them).

### 5.5 Planning parameters

The collapsed **Planning parameters** section on the **Plan** page exposes the settings the automatic planner uses to size and place screws (the collapsed **Manual Screw Defaults** section next to it holds the length/diameter defaults for manually added screws). Each field is validated and saved immediately (Qt `QSettings`), so a value survives an application restart.

| Field | Default | Meaning |
|---|---:|---|
| Pedicle fill | 0.80 | Screw diameter as a fraction of the narrowest measured pedicle (isthmus) width |
| Wall clearance | 0.0 mm | Minimum distance kept between the screw and the cortical wall |
| Anterior margin | 4.0 mm | Bone kept ahead of the tip, measured along the screw's axis to the anterior vertebral body cortex |
| Max convergence | 35° | Largest medial convergence angle the planner may use |
| HU threshold | 123 HU | Trajectory HU below which the loosening-risk warning is flagged |
| Narrow pedicle (mm) | 5.0 mm | Pedicle width below which the planner widens the entry search and marks the level narrow |
| Accepted breach | A only — no breach | Worst Gertzbein grade automatic planning may accept: "A only — no breach", "Up to B (< 2 mm)" or "Up to C (< 4 mm)". The limits are the grading's own (exactly 2.0 mm is grade C, so "Up to B" refuses it). Narrow-pedicle search permits lateral (in-out-in) breach. See the following row for the legacy craniocaudal exception. Every screw must stay within the selected grade and keep the medial (canal-side) wall intact |
| Place narrow screws even if not contained | Off | After exhausting facet grade 0–1 trajectories that pass the narrow rule, including outside the target angle window, legacy may place the smallest catalogue screw with a craniocaudal breach. The selected breach grade and medial wall clearance still apply. The screw carries a warning |
| Parallel to upper endplate | On | Aims the trajectory along the upper endplate instead of horizontally |
| Endplate band | 10° | How far from the endplate direction the optimizer may angle the screw while the option above is on, measured as the true 3-D angle between the screw and the endplate plane (so a coronally tilted endplate is judged the same on both sides) |
| Construct alignment | 0.30 | Weight given to lining screw heads up for the rod and agreeing on convergence across levels (see 5.6) |

Select **Reset Defaults** to restore every value in this table, along with the planner mode, trajectory family, and the Safety and Density objective weights described below, and save them all immediately. The traditional thoracic planner uses a fixed −5° lower convergence limit for T1–T12. The traditional L1–L5 and S1 planner uses a 0° lower limit by default. Neither lower limit appears in the panel.

#### Endplate reference for a rough fit

"Parallel to upper endplate" aims each level along that level's own fitted upper-endplate plane — but on a real study, some levels' superior surface is not a clean plane to begin with: a compression fracture or a Schmorl node breaks it into a shape the plane fit cannot follow, and a screw aimed at that broken fit would be tilted by the irregularity rather than by the true endplate. The planner tells the two cases apart by the fit's own residual (RMSE):

- **RMSE ≤ 1.5 mm:** the fit is trusted and used directly — `endplate_reference` = `own`, no warning.
- **1.5–3.0 mm:** still the level's own fit — `own` — but flagged with the rough-fit warning ("Upper endplate fit is rough (RMSE _x_.x mm) — check the sagittal view"), since a single lumbar CT voxel is about 1 mm and 1.5 mm is roughly where the fit stops being distinguishable from the mask's own stair-steps.
- **Above 3.0 mm, or no fit at all:** the level's own fit is no longer trusted to aim with. The threshold sits about two to three lumbar CT slices deep — well past the stair-step noise the 1.5 mm warning is about, and about the depth a real compression fracture or Schmorl node reaches. The planner instead aims along the inverse-distance-weighted average of the nearest well-fitted ("trusted") levels within two levels above and below — `endplate_reference` = `neighbours` — with a warning naming which level(s) it borrowed from: "Endplate reference: own upper-endplate fit too rough (RMSE _x_.x mm); aimed along T12 and L3 — check the sagittal view" for a rough own fit, or "Endplate reference: no upper-endplate fit; aimed along T12 and L3 — check the sagittal view" when there was no own fit to be rough about at all. With no trusted neighbour within reach — `endplate_reference` = `none` — the Legacy planner falls back to a horizontal trajectory and the Optimizer searches the sagittal angle around the pedicle axis, each with its own warning: "...and no well-fitted neighbour; used horizontal sagittal trajectory" (Legacy) or "...and no well-fitted neighbour; sagittal angle searched around the pedicle axis" (Optimizer), or "Upper endplate unavailable; " followed by the same ending when there was no fit to be rough about at all.

S1 and the sacrum are excluded from this borrowing in both directions: the lumbosacral angle differs from L5's own by 15–30°, so S1 never lends its normal to L5 and never borrows one back, whatever its own fit looks like.

Whichever reference was actually used, the planner reports the endplate angle against it — never against a rejected own fit — and the screw's later re-grade (5.9, ScrewTool) measures the same angle against the same reference, so the two never disagree. The reference is recorded per screw as `endplate_reference` (`own` / `neighbours` / `none`), shown in the Review page's Details section (5.9) and exported as the `endplate_reference` CSV column (section 9).

### 5.6 Trajectory Optimizer

The **Planner** combo in Planning parameters selects between two back-ends for **Plan Screws**:

- **Optimizer** (default) — enumerates a dense grid of straight candidate trajectories per pedicle (entry offset × convergence angle × craniocaudal angle × catalogue length), grades every candidate in a single pass, discards infeasible ones, and ranks the rest by a weighted sum of five normalised objectives (each 0–1):
  - **Safety** — minimum cortical wall clearance, saturating at 3 mm.
  - **Density** — mean trajectory HU, normalised over 100–600 HU. Only the screw-cylinder voxels inside the planned vertebra count, so soft tissue, fat, or CSF the cylinder passes through outside the bone does not lower it, and a candidate with no sample inside the vertebra scores the worst density. The CBT planner (below) uses the same figure.
  - **Length** — screw length as a fraction of the longest catalogue length.
  - **Endplate** — how parallel the trajectory is to the upper endplate, within a 15° tolerance.
  - **Centering** — how close the trajectory passes to the pedicle isthmus centre, relative to the isthmus half-width.
- **Legacy** — the original greedy entry/target search used before the optimizer was added.

Default weights (shown as a percentage of the nominal weight, 0–300%, in the panel): Safety 100% (1.0), Density 50% (0.5), Length 20% (0.2), Endplate 30% (0.3), Centering 30% (0.3). A sixth weight, **Construct alignment** (default 30% / 0.3, internally the `rod` weight), does not affect single-screw scoring; it only governs how much a multi-screw plan may trade an individual screw's score to line up the screw heads on the same side and to bring converging levels' angles into agreement (see below). Only the Safety, Density, and Construct alignment weights are exposed as sliders in the panel; Length, Endplate, and Centering stay at their defaults in this version.

Both traditional planners require the final entry and tip to lie on the requested side of the vertebral body centre. They skip the side if no eligible trajectory meets that rule. The log names the same-side rule only when a trajectory passes the other eligibility checks. An existing containment or catalogue-diameter reason takes precedence. CBT is exempt.

A candidate is feasible only when it keeps at least the configured wall clearance, keeps its convergence angle within the configured range, and keeps the configured Anterior margin of bone ahead of its tip, measured along the screw's own axis to the anterior vertebral-body cortex — the distal shaft, like the rest of the shaft, otherwise only needs to stay contained and keep the configured Wall clearance (see 5.4, "Entry point and screw length"). For a normal-width pedicle the optimizer requires zero cortical breach. For a width below the "Narrow pedicle" threshold (5.0 mm by default) or flagged as uncertain, the planner searches a wider entry grid and starts with the level's usual diameter recommendation. For a normal-width pedicle, the optimizer also searches a ±3 mm grid if the default grid yields no feasible facet grade 0–1 trajectory in the preferred convergence window. If the search still needs a fallback, the optimizer compares the results from both grids. For a narrow pedicle the optimizer requires intact medial (canal-side) and craniocaudal walls. By default it accepts no breach. "Up to B (< 2 mm)" and "Up to C (< 4 mm)" allow a lateral (in-out-in) breach within the selected "Accepted breach" grade. With an allowed lateral breach, Wall clearance applies at the medial wall. A contained screw must meet Wall clearance around the entire graded shaft. The head itself is seated on the dorsal cortex along the screw's own axis (see 5.4) and rejected as unreachable when the same vertebra's bone still lies within 15 mm behind it along that axis, since a real drill would have to pass through that bone first. The selected length on each trajectory is ranked using the length rules in 5.4. The optimizer checks the single-screw grade before selecting a trajectory or relaxing the endplate band. Both methods prefer a better grade and smaller breach before a larger diameter within the same facet and convergence tier. If no diameter from the recommendation down to the catalogue minimum admits a feasible trajectory, the pedicle is planned by the legacy method instead and the screw's warnings include "Optimizer found no feasible trajectory; legacy planner used." For a normal-width pedicle the legacy method steps the diameter down the catalogue until the screw has no breach -- or, under "Up to B" or "Up to C", a breach within that grade that is not medial -- and skips the side with "no contained _side_ screw diameter in the catalogue" when no diameter qualifies. For a narrow pedicle, the legacy fallback also steps down to the catalogue minimum and slides the entry laterally and keeps whichever entry leaves the least screw in the canal. It then places the screw only if the result passes the optimizer's narrow rule — no medial (canal-side) or craniocaudal breach, and a lateral breach within the "Accepted breach" grade (none at all by default), with the required shaft clearance. Otherwise, by default, the side is left unplanned: it is named in the "No screw planned" status note, and the log records the reason naming each figure that failed (for example "narrow left pedicle: no contained trajectory (grade C, medial breach 1.2 mm) — not placed" or "… (grade B, lateral breach 1.5 mm beyond the accepted grade A) — not placed"). With "Place narrow screws even if not contained" enabled, the planner considers those screws only after exhausting facet grade 0–1 trajectories that pass the narrow rule, including those outside the target convergence window. The smallest catalogue screw can qualify through this option if its craniocaudal breach is within the selected grade and it keeps the required medial wall clearance. It carries the applicable breach and placement warnings. The planner ranks these candidates by facet tier (grades 0 and 1 share a tier), screw grade, breach distance, distance to the target convergence window, and diameter.

The Optimizer filters for cephalad facet grades 0–1 before applying the endplate band. Grade 1 reduces the total score by 0.25 times the Safety weight. The `facet` entry records the unweighted penalty on surviving grade-1 candidates. A missing cephalad label has grade 0. Both planners may propose a grade 2–3 screw with a Safety warning naming the grade after exhausting grade 0–1 options, including eligible screws allowed by "Place narrow screws even if not contained". For facet fallbacks, the Optimizer starts with the lowest facet grade that passes single-screw grading and applies the endplate rule within that grade. The planners prefer a lower facet grade, then an angle inside the target window. When both facet fallbacks are in the preferred window and have the same facet grade and breach, a smaller Legacy screw cannot replace the larger Optimizer screw. The shared confidence score breaks ties between facet fallbacks with equal priority, breach and diameter.

Traditional L1–L5 and S1 planning excludes negative convergence. L5 targets 15–35° and S1 targets 20–35°, intersected with the configured limits. The Optimizer checks facet grade and removes negative convergence before building the endplate pool, then applies the level window. The planner checks the available diameters, target rays and body-centred sweep within that window using the existing entry search and catalogue limits. If the target window is empty or no in-window trajectory passes, the body-centred sweep continues through the configured nonnegative range. At S1 the relaxed range is 0–35°, intersected with the configured limits. An eligible recheck using the previous width judgement also searches the target window first. The displayed width remains the current measurement, and the narrow flag and diameter warning follow the policy used to choose the screw. Among relaxed candidates in the same facet tier with the same breach grade and breach distance, the planner prefers the angle closest to the target window, then the larger diameter, then the higher score. If the configured limits and the level window do not overlap, distance is measured to the original level window. An otherwise feasible nonnegative angle outside the target range carries a "Convergence window relaxed" Safety warning naming the angle and range. If the search fails and a diverging path passed the other feasibility checks, the side can be skipped with "no converging trajectory found". CBT is exempt from the traditional no-divergence rule because its trajectory diverges laterally by design (5.7).

S1 corridors are placed by aim rather than by the isthmus search. The S1 label holds the body and the posterior arch with the canal between them, and most of the ala is labelled sacrum, so the isthmus search tends to settle on the lamina with an axis along the ala. Instead, anatomical seed lines that converge 20–40° and run parallel to the S1 upper endplate are cast back from targets inset from the local anterior cortex at each target height and lateral position. The seed sets the search origin and axis. Every proposed S1 screw must satisfy the separate 35° cap. Among unbroken S1 runs of at least 30 mm, the line with the greatest minimum clearance over its core sets the S1 pedicle centre and axis. The width is the lower quartile of that core clearance. A side without such a line, or one no search found, keeps its earlier result, and an endplate steeper than 45° along a line leaves that line in the axial plane. Containment still counts only the S1 label, so a screw that runs into the ala labelled sacrum is graded as a breach. The "High convergence angle" review flag starts above 35° at S1 and above 30° elsewhere.

When more than one screw is planned on the same side, the optimizer re-ranks each pedicle's top candidates so the screw heads line up along a common line and neighbouring levels' convergence angles agree — a proxy for how much the rod has to be bent and twisted. It may trade away at most 10% of a screw's own best score to reduce this misalignment, weighted by the Construct alignment slider. After planning, the status bar and the auto-screw status line report the result as "Construct: rod fit *x* mm (L), *y* mm (R) · convergence spread *a*° (L), *b*° (R)," and each screw's metrics carry `score`, `score_components`, `rod_misalignment_mm`, and `convergence_deviation_deg`. The construct summary requires Optimizer mode.

When a traditional plan includes L5 and S1 on the same side and their entry points differ laterally by more than 3 mm, the planner searches the S1 posterior surface at the final L5 entry’s mediolateral coordinate (LPS X). A replacement must reduce it by at least 2 mm, preserve the original length or extend it, and match the breach grade and depth, facet grade, diameter, and convergence-window fit. If the original trajectory meets the endplate band, the replacement must also meet it. When the band is enabled, eligible candidates within it rank ahead of those outside it, then by lateral offset. An aligned screw outside the band carries an "Endplate band relaxed" warning with the measured deviation and configured tolerance. If the search fails, the planner keeps the original screw. Rod bending and polyaxial heads accommodate differences in depth and height. The project coordinator set a 10 mm review threshold. A remaining lateral offset greater than 10 mm carries the warning "Rod line to L5 deviates laterally by *N* mm".

Runtime is approximately 2–3 seconds per pedicle on a typical CT; multi-level cases take proportionally longer because pedicles are planned one at a time. There is currently no per-level progress indicator during planning — only the three coarse status messages "Analyzing vertebral pedicles...", "Analyzed N vertebrae, M with pedicle data. Planning screws...", and "Planned N screw trajectories."

### 5.7 Cortical Bone Trajectory (CBT) Mode

The **Trajectory** combo in Planning parameters selects the trajectory family **Plan Screws** aims for:

- **Traditional** (default) — a convergent pedicle screw following the pedicle axis, planned by either back-end above.
- **Cortical bone trajectory** — a short, narrow screw that starts at the pars/lamina junction, just inferior and medial to the pedicle isthmus, and runs cranially and laterally into the vertebral body: the mirror image of a traditional screw. It gains its pull-out strength from cortical bone contact along the way rather than from filling the pedicle, which is the technique's advantage in osteoporotic bone. Selecting CBT replaces the trajectory search entirely — neither the optimizer's candidate grid nor the legacy planner's medial search is used — regardless of the Planner mode selected.

Starting angles follow the CBT literature: cranial angle ≈25° and lateral angle ≈12°, each swept ±5° in 2.5° steps to find the best-scoring direction. The implant catalogue is 5.0/5.5/6.0 mm diameters and 30/35/40 mm lengths — narrower and shorter than the traditional catalogue. Candidates are ranked by safety and density in equal proportion (cortical purchase is the point of the technique), and must have zero breach and the configured wall clearance, and keep the configured Anterior margin of bone ahead of the tip measured along the screw's own axis — the same anterior rule as the Optimizer (5.6) — to be feasible; ties favor the longer, then the wider, screw.

Every planned CBT screw carries a fixed warning reminding the reviewer to rule out the technique's contraindications on the CT, since the planner has no way to detect them automatically: "CBT consensus contraindications: spondylolisthesis grade >= 3, pars defect, absent lamina/isthmus, degenerative scoliosis with vertebral rotation above grade II (Zhang 2024)." A side that has no feasible CBT trajectory is dropped rather than silently substituted with a traditional trajectory, since the two techniques place their heads in different locations and mixing them would break the construct.

CBT screws are graded through the exact same finalization path as traditional screws — the same mask-based Gertzbein-Robbins breach and wall-clearance logic, HU statistics, bone-quality warnings, and facet/Heary classification described in sections 5.9 and 5.10 — so a CBT screw's grade and metrics are directly comparable to a traditional one on the Review page and in exports. Starting angles are from Zeng et al. (2024, *Orthopaedic Surgery*, CT-based CBT trajectory morphometry); the contraindication note is from Zhang et al. (2024, *Asian Spine Journal*, Delphi consensus on CBT indications).

### 5.8 Review in Screw MPR

1. Select a screw from the list, MPR, or 3D.
2. Select **Screw MPR**.
3. Review Oblique Axial, Oblique Sagittal, and Cross-section images.
4. Move **Position** from entry to tip to inspect the corridor.
5. Select **Std MPR** to restore standard planes.

Screw MPR shows the selected screw. Standard MPR shows screws intersecting the current slice.

#### Moving the screw-aligned planes

The oblique planes are not frozen. You can look around the screw without leaving screw-aligned review:

| Control | Action |
|---|---|
| Mouse wheel | Slide the plane along the screw axis (the same travel as **Position**) |
| `Shift` + wheel | Rotate the plane around the screw axis |
| Middle-drag | Offset the plane sideways, keeping the screw direction |
| `Ctrl/Cmd` + wheel | Zoom |
| Right-drag | Adjust window/level |

Each pane's readout shows the current rotation and offset, so a view you have moved is never mistaken for the canonical one. Rotation is useful for checking the medial wall along the whole corridor rather than only in the plane the screw happens to define; a sideways offset lets you compare the trajectory against the pedicle wall a few millimetres to one side of it.

Selecting a different screw, or returning to **Std MPR** and back, resets rotation and offset to zero.

#### Screw MPR in 3D

While Screw MPR is active, the 3D view replaces the standard axial/sagittal/coronal plane indicators — which no pane shows any more in this mode — with the three screw-aligned planes, each drawn as an 80 mm square centred on the screw and coloured like the header of the pane showing it: Oblique Axial in the axial pane's colour, Oblique Sagittal in the sagittal pane's, Cross-section in the coronal pane's.

The cross-section itself is shown as a real textured CT slice in 3D, not just a coloured indicator plane: it follows **Position**, rotation, and the plane offsets exactly like the Cross-section pane, and it samples the CT at the Study page's Window/Level sliders (8). A right-drag window/level change made inside an MPR pane changes only that pane, not the sliders, so it is not carried over to the 3D slice — use the sliders when you want the two to match. This holds in both **Vertebrae** and **Full CT** mode (see 4).

Only the vertebra the selected screw is graded against — the same one its Gertzbein-Robbins grade and Endplate angle are measured on — is opened at that plane; every other level in the scene stays completely whole, in both 3D modes. The slice itself shows the cut vertebra's own section at full opacity, with the surrounding anatomy faded, so the section you are studying is unmistakable against its context. Screws themselves are never cut. A vertebra mesh rebuilt while Screw MPR is open — for example after re-running segmentation — is cut at the same plane, and moving **Position** from entry to tip (or the mouse wheel over the Cross-section pane, 1 mm per notch) moves the cut with it. When the selected screw's vertebra cannot be resolved from the segmentation, the slice still shows but nothing is cut.

**Planes On / Off** (section 8) shows or hides whichever set of planes is current, standard or screw-aligned; it never affects the textured slice itself. **Cut View**, in the 3D pane's top-left corner while Screw MPR is active, points the camera straight down the screw at the cross-section from the entry side — useful for judging the trajectory's position within the cut face at a glance. It only reframes the camera on request; it never moves the view on its own. **Std MPR** removes the cut and the slice, and restores the standard planes.

### 5.9 Screw Metrics and Grading

#### The Review page layout

The **Review** page is built around the per-level screw list, which takes most of the page. At the very top sits the **Construct** map (see 4). Above the list, the key numbers for the selected screw are shown large: level and side, diameter (editable in place), length, a coloured Gertzbein-Robbins grade chip, and a checkable **✓ Reviewed** button that marks the selected screw as checked by you. Just below that sits a single collapsed line with the warning counts per category, such as "⚠ 1 safety · 2 image" (or "✓ No warnings"), that expands on click to the full warning text grouped under **Safety**, **Image** and **Info** headings — the same warning lines every list in the app already used, just collapsed by default so it does not compete with the numbers above it. The action buttons — ‹ › previous/next navigation, **Screw MPR** / **Std MPR**, **Edit** (a menu, see section 6), and, alone on a second row, **Delete Screw** — sit in a fixed two-row block right under the list. While Screw MPR is active, a **Position** slider, **Rotation** spin box, and **Reset view** button appear in two rows under the action buttons, Position on the first and Rotation with Reset view on the second (5.8).

The list's columns are **#**, **Level**, **Side** (**L** or **R**, `--` when unknown), **Ped.** (measured pedicle width; the header tooltip spells it out), **Ø**, **Len**, **Grade**, and **⚠**. The **⚠** column is a coloured chip showing the count of that screw's warnings (blank at zero); its colour is that of the worst category the screw has (red Safety, amber Image, grey Info), and its tooltip lists the lines grouped by category, so which screws deserve a second look is visible at a glance without opening each row. A screw marked **✓ Reviewed** reads "1 ✓" in the **#** column, carries a "✓" and a thin outline on its Construct chip, and is counted in the header ("Screw 2 of 6 · 3 reviewed"). Any change to the screw's position, size or grade — a drag in an MPR or 3D view, an entry or tip edit, a diameter change, a Screw MPR edit, a re-plan, or a re-grade that changes its grade — clears the mark automatically; only selecting another screw leaves it alone. When every screw is reviewed the ④ Review step on the rail shows done. The mark is saved in the plan JSON as a per-screw `reviewed` flag (plans saved earlier load as not reviewed). It is a reviewer's bookkeeping aid, not a clinical validation. Auto/manual provenance is in the collapsed Details section below (**Source**) and in the CSV export (section 9).

Warnings fall into three categories, worst first, matched by keyword on the warning text (anything unrecognised counts as Info):

- **Safety** — something that may injure or that the plan accepted against its own rules: an estimated breach or "Breach distance", a "Medial breach … canal side" note, a "Narrow pedicle" note, "Not contained — placed only because …", "Facet violation", "Convergence window relaxed", and "Cortical clearance … below …".
- **Image** — the measurement the plan rests on is not trustworthy, or the screw was never graded: "Pedicle width uncertain", the endplate notes ("Upper endplate fit is rough", "Endplate reference: …", "Upper endplate unavailable", "Endplate band relaxed"), "PCA axis unreliable", "Not graded" / "Grade N/A", and the study-level "Gantry tilt" and "Slice spacing is not uniform" notes.
- **Info** — how the screw was chosen, or a reminder: "Diameter reduced …", "Prior pedicle width judgement used for planning", "Entry moved … laterally", the CBT consensus contraindication note, "Rod line to L5 deviates laterally by …", "Optimizer found no feasible trajectory; legacy planner used", "High convergence angle", the bone-quality (HU) notes, and the "No estimated breach" status line (shown, never counted).

The categories only sort the lines for reading; they are not a clinical risk rating, and every plan still needs review on the CT.

Below the action row, the remaining per-screw metrics (Convergence, Craniocaudal, Endplate, Alignment, Trajectory HU, Surface HU, Source, Body HU, Wall margin, Facet, Heary, Trajectory, Pedicle) sit in a collapsed **Details** section, described in full below — the Gertzbein-Robbins grade itself is not repeated there, since it is already the chip shown large above the list. **Measurements** (section 7) are collapsed at the bottom of the same page.

The **Review** page reports:

- **Convergence:** the signed axial angle toward the midline. Positive is medial (tip toward the midline); negative is lateral.
- **Craniocaudal:** the signed elevation of the trajectory above the axial plane. Positive is cranial. For a converging screw this differs slightly from a sagittal-projection angle.
- **Endplate:** the signed angle of the trajectory relative to the reference it was measured against; positive is tip-cranial, 0 is parallel. The "Parallel to upper endplate" planning option aims directly for 0° within the configured endplate band. The reference is normally the level's own upper-endplate fit, but for a rough or missing fit it is instead the nearest well-fitted neighbouring level(s) — see "Endplate reference for a rough fit" in 5.5. When the reference is `own` the row reads a plain "+2.3°"; when it is `neighbours` it reads "+2.3° vs T12, L3" and the tooltip names the borrowed level(s); when it is `none` there is no reference to measure against, so the row reads "--".
- **Alignment:** how this screw sits in the multi-screw construct — its rod-line offset (`rod _x_ mm`) and how far its convergence angle differs from its neighbours (`conv ±_y_°`). Both describe the whole side rather than the one screw, so dragging any head re-measures them for every screw on that rod, and deleting one refits the line over those that remain. Populated only when the construct was harmonised by the Optimizer (see 5.6); Legacy-mode screws and screws you place by hand leave this row blank.
- **Safety (grade):** a Gertzbein-Robbins grade computed from the cylinder-surface distance to the vertebra boundary on the TotalSegmentator mask. HU plays no role in the grade; the reported mean and minimum HU along the trajectory are informational only. The grade reads `N/A` until a TotalSegmentator mask exists for the screw's vertebra.
- **Pedicle:** the measured pedicle isthmus width. Coronal and pedicle subregion measurements use the inscribed diameter on the isthmus section. It is shown in red when the level fell below the "Narrow pedicle" threshold, meaning the planner widened the entry search and protected the medial wall, accepting a lateral (in-out-in) breach only within the "Accepted breach" grade. The same red marking, with the width followed by `?` and the row reading "width not trusted", means the analyser rejected the measurement itself (it fell outside the plausible band for that level, in either direction). The narrow policy is applied either way, but only a trusted width is quoted as a finding.

**Entry cortex.** Grading starts 3 mm past the point where the screw's axis first enters the vertebra, not at the head. A head seated on the dorsal cortex (5.4) straddles the surface it enters, so grading it from the head would read every screw as a breach of up to its own radius before it ever reaches the pedicle — on the project's sample study, 11 of the 12 re-seated screws graded B or C for nothing but the entry cortex. Gertzbein-Robbins grades the pedicle wall, not the entry cortex, so this 3 mm entry zone is excluded from the check. It is measured from where the axis enters bone rather than from the head itself: a head placed proud of the bone also skips its own stretch in air before the axis enters the vertebra, and a head buried in bone gets only its first 3 mm treated leniently — far short of the isthmus, where a medial breach actually matters. A screw whose axis never enters the vertebra is graded from its head, so it still reads as the breach it is. The same 3 mm is excluded from every figure taken from grading — the grade itself, breach distance and direction split, the Wall margin, and the mean/min HU in the Trajectory HU row (CSV `mean_hu` / `min_hu`). This applies to every graded screw: automatic proposals from the Optimizer and Legacy planners and the displayed grade of CBT screws, manually placed screws, screws you drag or otherwise edit, and screws re-graded after segmentation or on plan load — so dragging a planned screw never re-grades it by a stricter rule than the one it was planned under. One consequence: a plan saved by an earlier build may show better grades when it is re-graded now — on load while a segmentation is available, or after running segmentation again — because the entry cortex is no longer graded (see also section 9).

For a reliable width at or above the Narrow pedicle threshold, automatic sizing targets a diameter at or below 80% of the measured isthmus width, subject to the catalogue minimum. A narrow or uncertain width starts the search at the level preset. The planner keeps the tip at least 4 mm behind the anterior cortex measured along the screw's own axis, and selects lengths from the 25-55 mm catalogue in 5 mm steps. Wall clearance now defaults to 0 mm; raise it in Planning parameters if you want a buffer beyond the zero-breach requirement (5.6). A clearance of exactly 1.0 mm saved by an older build is reset to 0 mm once, with a note in the status bar, because that value was the old default rather than a choice; any other saved value (0.5 mm, 1.5 mm) is respected and stays visible in that spin box, as is a 1.0 mm you set yourself afterwards. The "Parallel to upper endplate" checkbox and its tolerance spin box (the endplate band, 10° by default) aim the trajectory at the upper endplate instead of horizontally; both live in Planning parameters alongside the sizing fields. These values are workflow presets, not universal clinical recommendations.

### 5.10 Screw Quality Metrics

Once a screw is graded against a segmentation, the Review page's Details section (Body HU, Wall margin, Facet, Heary rows) and the CSV/JSON export report a bundle of literature-based bone-quality and safety measurements:

- **Trajectory HU (mean / min), exported as `trajectory_mean_hu` (CSV and JSON) and `trajectory_min_hu` (JSON `metrics` only):** the mean and minimum HU (Hounsfield units) sampled along the screw's cylindrical trajectory, entry zone included, but only at voxels inside the screw's own vertebra label (soft tissue, fat and the spinal canal are ignored, so a head seated outside the cortex does not lower the figures). When no sample falls inside the label the values are empty (N/A). This is a separate figure from the **Trajectory HU** row in Details (CSV `mean_hu` / `min_hu`, see 5.9), which samples the same label-only voxels but excludes the 3 mm entry zone; it is likewise empty when no sample falls inside the label.
- **Pedicle HU:** mean HU restricted to trajectory samples within 10 mm of the pedicle isthmus centre. Auto-planned screws only — a manually placed screw has no isthmus centre to sample around.
- **Vertebral body HU:** mean HU of an 8×8×6 mm ellipsoidal region of interest at the vertebral body centre, intersected with that vertebra's segmentation label. Auto-planned screws only, for the same reason.
- **Trajectory/body HU ratio:** trajectory mean HU divided by vertebral body HU.
- **Minimum cortical wall distance ("Wall margin"):** the closest approach, in mm, between the screw and the cortical wall (past the 3 mm entry zone, see 5.9).
- **Heary breach direction:** the anatomical direction of the worst cortical breach — medial, lateral, anterior, posterior, superior, or inferior (Heary 2004). Reported as "mediolateral" for a medial/lateral breach on a manually placed screw with no known side, and "none" when there is no breach.
- **Facet-joint violation grade (0-3):** an approximation of the Babu (2012) grading, measured from the proximal third of the screw to the cephalad vertebra's segmentation label — 0 no contact, 1 abuts the facet within 1 mm, 2 enters it by up to and including 1 mm, 3 penetrates it by more than 1 mm.
- **Surface HU (Details row "Surface HU", CSV `surface_hu_low_pct` / `surface_hu_mid_pct` / `surface_hu_high_pct` / `surface_hu_samples` / `surface_hu_coverage_pct`):** the share of CT samples on the screw's outer surface that read below 130 HU, 130–249 HU, and 250 HU or more, shown as "low / mid / high %"; the tooltip gives the sample count. A trailing `*` means part of the surface lies outside the CT, so the shares describe only the part inside it; the tooltip and `surface_hu_coverage_pct` say how much. Samples cover the shaft from 3 mm past where the axis enters the vertebra (as in 5.9) to the tip, and, unlike the trajectory HU, samples outside the vertebra label count too — soft tissue or canal against the thread is what this shows. Each sample reads its nearest voxel, so the shares are of samples, not of surface area. They are CT numbers, not a tissue classification or a fixation-strength estimate. Blank ("--") without a CT or segmentation, or when no sample falls inside the CT. The bins follow the open-source 3D Slicer pedicle-screw training module.

Details and the export also warn when a measurement crosses a literature threshold:

| Metric | Threshold | Warning | Reference |
|---|---|---|---|
| Trajectory HU (`trajectory_mean_hu`) | below 123 HU | Loosening risk | Yamamoto 2025; Dhar 2026 |
| Vertebral body HU | below 132 HU | Osteoporosis | Sankar 2026 |
| Vertebral body HU | below 141 HU (and not already osteoporotic) | Low bone density | Sankar 2026 |
| Trajectory/body HU ratio | below 1.0 | Loosening risk | Yang 2026 |
| Facet-joint violation grade | 2 or higher | Facet violation | Babu 2012 |

These bone-quality warnings are generated only for automatically planned screws; a manually placed screw still receives the full metric bundle but not the bone-quality warnings. Re-grading a plan — after running segmentation again or on plan load, whenever a segmentation is already available — regenerates the breach-distance and cortical-clearance warnings for every screw.

### 5.11 Optional Pedicle Subregion Model

The **Segment** page's **Advanced options** toggle shows and hides **Use pedicle subregion model**, off by default. When enabled, the app looks for a locally installed nnU-Net model that segments a vertebra into pedicle/corpus/lamina/spinous/transverse/articular subregions ([MICN-Lab/Spine_Subregions](https://github.com/MICN-Lab/Spine_Subregions); Da Mutten et al., *J Imaging Inform Med* 2026), located either through the **Model directory** field or the `PSS_SUBREGION_MODEL_DIR` environment variable. Both must point at an nnU-Net results folder containing `dataset.json` and `fold_*/checkpoint_final.pth`.

This is a source-install feature: it requires a non-frozen Python environment with `nnunetv2` installed, and its memory needs are similar to TotalSegmentator's `3d_fullres` configuration (a GPU is recommended). The standalone macOS and Windows packages do not support it — see [Desktop Build Guide](BUILDING_DESKTOP.md). Note: the Spine_Subregions release currently published upstream uses an nnU-Net v1-style folder layout, not the nnU-Net v2 layout this app expects, so it will not be recognized until it is re-exported — see the Desktop Build Guide for details.

When the model runs successfully, each side's pedicle isthmus is measured from its label first, falling back to the coronal cross-section search only for a side the label does not resolve. The segmentation status line reports "· pedicle model used", "· pedicle model ran but found no pedicle voxels" when the model ran but its output contains no pedicle label at all, or "· pedicle model unavailable: <reason>" when it could not run — a stage-2 failure never blocks the TotalSegmentator result underneath it.

The coronal search checks for a midline opening near body-centre height and measures the isthmus in the segment immediately behind the posterior body wall. At L5, this opening can contain sparse midline voxels. The isthmus search covers the first 5 mm behind the opening, and a fitted axis that would diverge on insertion is replaced by the axis from the body centre to the isthmus. If a side still has no measurement, the axial fallback requires a minimum physical area and width and considers only components at or behind the body centre. Pedicle analysis excludes disconnected fragments far from the main vertebra. The primary L5 search requires a coronal height of at least 6 mm. The earlier L5 search can measure a thinner corridor and supplies the measurement when the primary and axial searches find none. Traditional L5 planning also keeps the earlier coronal measurement available. It retries that geometry if the current search fails or before accepting a facet grade 2–3 fallback. A plan recovered by that retry carries the “Earlier L5 coronal geometry used for planning” note. The displayed segmentation and the mask used for screw grading retain the original labels.

### 5.11 Compare with a Reference Plan

**File → Reference Plan** compares the screws you have now with another plan of the same CT — an expert's plan, an earlier version of yours, or the automatic proposal saved for comparison. It is a teaching and self-check aid; the reference is the plan you chose, not a validated ground truth.

1. Choose **Load Reference Plan...** and pick a plan JSON (saved with **File → Save Plan**). The reference screws appear in 3D as amber translucent cylinders that cannot be selected or edited, and the comparison window opens. Nothing from the reference is added to your plan, saved with it, or exported.
2. The window lists one row per screw pair matched by level and side (case and spaces ignored): head and tip distance in mm, the angle between the axes, and the convergence, craniocaudal, length and diameter differences (Δ = current − reference), plus the Dice overlap of the two screw volumes. Screws only in one plan, screws without a level or side (never matched, even to each other), and screws whose geometry cannot be compared (zero length, no diameter) follow with the reason. The summary gives the pair count and means; spread (±) and 95% limits of agreement appear only from two pairs on, and with no pair it says "No comparable screws".
3. The results are a snapshot. After moving screws, click **Recompare** in the window (or **File → Reference Plan → Compare with Reference**).
4. **Show Reference Screws** hides or shows the amber reference screws; **Clear Reference** drops the reference. Loading another study clears it too.

A reference plan saved from a different CT series is refused. When either plan has no series ID, the comparison still runs but the window says the coordinate frame is unverified — check in 3D that the amber screws sit where they should. The exported HTML report never shows the reference screws.

## 6. Edit Screws

### 6.1 The Edit Menu

The Review page's **Edit** button opens a menu with four entries: **Move entry point**, **Move tip point**, **Move whole screw**, and **Cancel edit**. Choosing one of the first three starts that edit mode on the selected screw exactly as double-clicking the head, tip, or shaft would (6.2); **Cancel edit** ends edit mode; the screw keeps the position it was last moved to — it does not undo the move, matching `Esc` in direct editing (6.2). **Delete Screw** and the ‹ › previous/next buttons sit in the same two-row action block, with **Delete Screw** alone on the second row (5.9).

### 6.2 Direct Editing

Double-clicking still works exactly as before, alongside the Edit menu:

1. Double-click the large head to move the entry point only.
2. Double-click the pointed tip or distal shaft to move the tip only.
3. Double-click the middle shaft to move entry and tip together.
4. Double-click the blue guide handle to rotate the screw about its entry. The handle sits 60 mm behind the head, outside the bone, at the end of a green guide line, and appears on the selected screw only. Entry and length stay fixed, and the status bar shows the convergence and craniocaudal angles while you move (unsigned convergence when the screw has no side). The guide is a control only: it is not graded, saved, or exported.
5. Hold the left button and drag: the part moves while the button is down and stops when you release it. Drag again as often as you like; each drag starts from where the part is now, so pressing away from it does not make it jump.
6. Double-click again to finish.

The grade and warnings are recalculated when you release the button. During movement, the table, construct map and inspector show **grading after release**; previous safety measurements are hidden. The first actual movement clears **✓ Reviewed**. A gesture that does not change geometry keeps the review mark and creates no undo step. Each released stroke creates one undo step. Saving a plan or exporting CSV/HTML first finishes the active edit and grades its final position. Switching viewers, clicking another pane, changing selection or pressing `Esc` finishes the pending stroke before leaving its movement mode. After grading, the row uses the detected vertebra level; measurements from a previous level are discarded when they cannot be measured for the new level.
7. Press `Esc` to leave movement mode while retaining the last valid position. **Edit → Undo** (6.5) puts the screw back where the drag began.

During MPR editing the CT image remains fixed and the screw moves. After editing, Screw MPR realigns to the updated trajectory.

In Screw MPR the Oblique Axial and Oblique Sagittal panes show the same guide line and blue handle for the selected screw (the Cross-section does not). Double-click the handle, drag with the left button held, and double-click again: the screw rotates about its entry within that pane's plane, with entry and length fixed. The handle may lie beyond the CT image; it still follows the pointer. The pane holds still while you move and realigns when you finish.

### 6.3 Diameter

The diameter field accepts the value as written or as shorthand:

| Input | Result |
|---:|---:|
| `6.5` or `6,5` | 6.5 mm |
| `65` | 6.5 mm |
| `55` | 5.5 mm |
| `60` | 6.0 mm |
| `7` | 7.0 mm |

Values are normalized to 0.5 mm increments between 4.0 and 7.5 mm.

### 6.4 Delete

Select a screw and use **Delete Screw** or the `Delete` key.

### 6.5 Undo and Redo

The menu bar's **Edit** menu has **Undo** (`Ctrl+Z`) and **Redo** (`Ctrl+Shift+Z` or `Ctrl+Y`) for changes to the screw list: adding a screw (by clicks or with **Insert at crosshair**), deleting one, moving it (one whole drag — including a guide-handle rotation — or one edit-mode click is one step), changing the selected screw's diameter (a run of changes to the same screw is one step), and accepting an automatic plan (the whole batch is one step). The menu entries name the step they will undo or redo, such as "Undo Delete Screw", and are greyed out when there is nothing to undo or redo; the status bar confirms each step, for example "Undo: delete screw". A restored screw comes back at the same place in the list, is graded again against the current segmentation ("N/A" without one), and is selected. Review marks are not undo steps: a screw the step does not move keeps its **✓ Reviewed** mark, and a restored screw comes back unreviewed. The last 50 steps are kept. Making a new change after an undo discards the steps you could have redone. Opening a new study and loading a plan clear the history. Undo does nothing while you are dragging a screw, and measurements and segmentation edits are not part of the history.

## 7. Manual Tools

Add Screw, Distance, and Angle are buttons in the tool palette (see 4); **Measurements** (the mode combo, list, and Show Cut / Edit / Delete buttons) live in a collapsed section at the bottom of the **Review** page (5.9).

### Add Screw

1. Select **Add Screw**.
2. Click the entry point in an MPR view.
3. Click the target point in the same MPR view.
4. Review and adjust the new screw.

### Insert at crosshair

One click places a screw at the current MPR crosshair using the **Manual Screw Defaults** (length, diameter, convergence, craniocaudal):

1. Move the crosshair to the entry point in the standard MPR views.
2. On the **Plan** page, select **Left** or **Right** next to **Insert at crosshair**. The side is required and decides which way "medial" points, wherever the patient lies in the scan.
3. The screw is created, graded and selected. Positive convergence aims the tip medially, positive craniocaudal cranially; both default to 0° and can be set from −89° to +89°.

Nothing is placed when the tip would leave the CT; the status bar says why. The buttons stay disabled until a study is loaded and while Screw MPR is active, because its slices do not pass through the stored crosshair. The four Manual Screw Defaults are remembered for the next session.

### Distance and Angle

- **Distance:** click two points in one MPR view.
- **Angle:** click three points; the second point is the vertex.

Measurements belong to the cut where they were created. They hide on another cut and reappear when the original cut is restored.

- Select **Show Cut** to return to the source cut.
- Click a measurement to select it and display yellow handles.
- Drag a handle to correct one point.
- Select **Edit** to re-measure the item.
- Select **Delete** or press `Delete` to remove it.
- A measurement taken while Screw MPR is active is listed as `(screw view)` with no cut position, because its points lie on a screw-aligned plane that is not stored with the measurement. **Show Cut** does not jump for it, and it can be neither edited nor moved by its handles: delete it and measure again in Screw MPR.

### Extract Screws from a Post-op CT

**Tools > Extract Screws from Post-op CT** finds the screws already implanted in the loaded CT and adds them to the plan as editable screws (source `extracted`), so they are graded, drawn in the MPR and 3D views, and listed on the Review page like any other screw.

- Metal is voxels at or above 2000 HU. On a real CT, blooming makes the rod and the tulips look thicker than the screw shafts, so the thick metal is found (metal deeper than 3-5 mm from its surface, grown back by the same distance) and subtracted, which leaves each shaft as a separate piece. Metal that subtraction left untouched — for example screws thicker than their rod — is instead eroded step by step until each screw comes loose. A piece is kept when it is elongated, 20-70 mm long and 3-10 mm thick, with a thin tip and its head at the back, and runs mainly front to back (a craniocaudal rod or a transverse cross-link does not); two pieces on one axis, no more than 10 mm apart, are joined into one screw. Small metal such as a clip is ignored.
- The entry is at the dorsal end, where the shaft meets the head, so the tulip does not count towards the length. A measured diameter outside 4.0-7.5 mm (blooming widens shafts) is clamped to that range and the screw's note keeps the measured width.
- Run segmentation first to get a grade, level, and side for each screw; without it they are added ungraded with no level or side. On a post-op CT the metal distorts the segmentation and blooming widens the screw, so each extracted screw notes that its grade is indicative only. The **Ped.** column stays empty unless the level was auto-planned, because the pedicle width comes from the planner's pedicle analysis.
- On twelve real post-op CTs (pedicle screw constructs over one to four levels) the tool found every screw in eleven and seven of eight in the twelfth, with no rod or connector taken for a screw, in 0.4-7 s each (the search runs in the background, so the window stays responsive); entries sit at the junction of shaft and head, and blooming makes diameters read about 0.5-1 mm wide. Metal artefacts can shift the axis or the diameter. Check every extracted screw against the images and correct it by dragging (6.2); the result is not clinically validated.
- Details → **Source** reads "Extracted from CT" for these screws. **Edit → Undo** (6.5) removes the whole extracted batch in one step; running the tool again adds the screws a second time.

## 8. Display Controls

**Window/Level** (window/level sliders, Bone and Soft Tissue presets) and **3D Rendering** (transfer-function preset, opacity — formerly named **Validation**) are both collapsed sections on the **Study** page (see section 4).

Overlay controls (the MPR zoom buttons and the 3D pane's floating buttons) are shown on the main view and on a maximised pane, and hidden while a view is a thumbnail. Swap a thumbnail into the main view with its enlarge button to use them.

### MPR

| Control | Action |
|---|---|
| Mouse wheel | Change standard MPR slice |
| Ctrl/Cmd + wheel | Zoom |
| `Pan` then left-drag | Move image and overlays |
| `− / + / Fit` | Zoom out, zoom in, or fit |
| Right-drag | Adjust window/level |
| Double-click header, or `Ctrl+M` | Maximise this pane; repeat to restore |

In Screw MPR the wheel and middle-drag move the screw-aligned planes instead; see 5.8.

### 3D

| Control | Action |
|---|---|
| Left-drag | Rotate |
| Mouse wheel | Zoom |
| Right- or middle-drag, Shift-drag, or `Pan` then drag | Move model |
| Double-click anatomy | Focus on a point |
| `Reset View` | Restore sagittal startup orientation |
| `Vertebra Transparency` | Reveal or obscure internal screws |
| `Planes On / Off` | Show or hide the MPR planes — the screw-aligned ones while Screw MPR is active |
| `Rod Line` | Show or hide each side's rod line in 3D and, dashed, on the sagittal and coronal planes (off by default; see below) |
| Double-click header, or `Ctrl+M` | Maximise the 3D pane; repeat to restore |

See 5.8 for how Screw MPR changes what these planes show and cut.

**Rod Line** (top-left, next to Reset View) draws, for each side with at least two screws, the best-fit straight line through the screw heads, running 5 mm past the first and last head. It is the same line the Alignment figure measures against (Alignment in 5.9), refitted whenever a screw is added, moved, resized or removed and cleared with a new study. In 3D it is a thin translucent tube; on the sagittal and coronal planes it is a dashed projection, because the line rarely lies in the slice; axial and Screw MPR planes do not show it. It is an idealised straight line for judging alignment, not a rod-bending plan. The toggle is not remembered between sessions.

Volume rendering uses the GPU on Windows and Linux and the CPU ray caster on macOS, where the OpenGL-to-Metal translation layer stalls during 3D texture upload. The choice is automatic and is recorded in the log.

### Virtual X-ray

**View → Virtual X-ray...** opens a separate window with two projections of the loaded CT side by side, the way the plan would look on intra-operative fluoroscopy: **AP** (beam along the patient's anterior–posterior axis, patient right on the viewer's left) and **Lateral** (beam along left–right, anterior on the left). Superior is up in both, and the edge letters name the patient axes as on the MPR views.

| Control | Action |
|---|---|
| `Ray-sum` | Mean attenuation along the beam, like a radiograph (default) |
| `MIP` | Brightest voxel along the beam |
| `Screws` | Show or hide the planned screws, drawn at their diameter in the 3D colour; the selected screw has a yellow outline |
| `Refresh` | Recompute both projections |

The window stays open while you work: it redraws when screws are added, moved, resized, removed or selected, and when a new study is loaded. The images are parallel projections of the CT, not calibrated fluoroscopy: there is no beam divergence or magnification. If the CT axes are tilted more than 2° from the patient axes, the window says so and the edge letters are approximate.

### Keyboard shortcuts

| Key | Action |
|---|---|
| `Ctrl+O` | Open a DICOM folder |
| `Ctrl+S` | Save the plan |
| `Ctrl+L` | Load a plan |
| `Ctrl+Z` | Undo the last screw change (6.5) |
| `Ctrl+Shift+Z`, `Ctrl+Y` | Redo the last undone screw change (6.5) |
| `Ctrl+Q` | Exit |
| `Ctrl+M` | Maximise the pane you last worked in; repeat to restore |
| `R` | Reset Camera: fit the MPR views and the 3D view (ignored while you type in a field) |
| `Esc` | Cancel a screw edit, a screw pointer-move lock, or a pending measurement edit |
| `Delete` | Delete the selected screw or measurement (ignored while you type in a field) |

## 9. Save and Export

- Save and load planning data in JSON format.
- Export supported planning tables as CSV.
- Export supported bone surfaces as STL.
- Export a single-file HTML report of the plan (see below).

Plan files use schema version 3, which adds a `metrics` field per screw carrying the bone-quality and safety measurements described in section 5.10, Screw Quality Metrics (trajectory/pedicle/body HU, HU ratio, minimum wall distance, Heary breach direction, facet violation grade); schema version 2 added `mean_hu`, `min_hu`, `warnings`, and `source` for each screw. Plan files saved by earlier versions still load; a plan loaded while a segmentation is already available is re-graded immediately, which recomputes available schema v3 metrics; analysis measurements without verifiable mask provenance are cleared. A plan saved by an earlier build may show better grades once re-graded this way, because the entry cortex is no longer graded (see 5.9) — nothing in the plan file itself changes. CSV export includes the renamed `convergence_angle_deg` and `craniocaudal_angle_deg` columns, `mean_hu`, `min_hu`, `source`, `warnings`, the schema v3 metric columns `trajectory_mean_hu`, `pedicle_mean_hu`, `body_mean_hu`, `hu_ratio`, `min_wall_mm`, `heary_direction`, and `facet_grade`, and — as the new last column — `endplate_reference` (`own` / `neighbours` / `none`, or blank when the screw never had an endplate reference recorded — for example a manually placed screw on a level with no pedicle analysis (not planned and not within two levels of a planned level, or placed after segmentation was re-run, which discards the analyses), or a screw from a plan saved by an earlier version), naming which reference the `endplate_angle_deg` column was measured against (see 5.5, "Endplate reference for a rough fit"), followed by the five surface HU columns (`surface_hu_low_pct`, `surface_hu_mid_pct`, `surface_hu_high_pct`, `surface_hu_samples`, `surface_hu_coverage_pct`, see 5.10). Within the same segmentation, regrading preserves planner measurements that cannot be remeasured. Replacing or clearing segmentation, and importing a saved plan, invalidates those measurements (5.2). Imported screws require review again. Each screw also carries a `reviewed` flag, the **✓ Reviewed** mark (5.9); it is an additive key within schema version 3, so a plan saved without it loads with every screw not reviewed.

The Save, Load and Export dialogs open in the folder you last used for a plan (or your Documents folder the first time), never in the application folder. A plan records the DICOM Series Instance UID only as a one-way SHA-256 digest (`series_uid_sha256`), which is enough to warn you when a plan is loaded against a different series but cannot be looked up in PACS. Older plans that hold the raw UID still load and are checked the same way; saving them again writes the digest only.

**File > Export Report...** (enabled once a CT is loaded) writes one self-contained HTML file: the application version and date, the research-use banner, the voxel spacing and image size, the planner settings that shaped the plan (planner mode, trajectory, accepted breach grade, narrow-pedicle threshold, and whether narrow screws are placed even if not contained), a table with one row per screw (level, side, source, diameter x length, grade, breach, medial breach, trajectory HU, warnings), the construct map, and screenshots of the four panes. Open it in any browser; it is HTML only, there is no PDF export. A pane that cannot be captured shows "image unavailable" instead. The report contains no patient name, ID, dates, series UID or file paths, but the screenshots show the CT and the plan, so handle the file as clinical-adjacent data under [SECURITY.md](../SECURITY.md) and review it before sharing.

Planning files, screenshots, and meshes may still be identifiable derivatives. Review them before sharing.

## 10. Troubleshooting

### CT Appears Too Small

Use `+`, enable `Pan` and drag, or select `Fit`. Use **Fit MPR** to reset all MPR views.

### TotalSegmentator Is Slow

- Use a CUDA GPU when available.
- Close memory-intensive applications.
- With the Total task or Fast quality, allow the first run to finish downloading model weights; subsequent runs reuse them.
- Remember that lower-resolution segmentation may reduce boundary accuracy.

### 3D View Is Slow or Stutters

Volume rendering falls back to CPU ray casting when no usable GPU context is available — over Remote Desktop, inside a virtual machine, or with software OpenGL. The application detects this and re-downsamples the volume automatically, so the view stays responsive at lower detail; the log records `render mode=cpu-raycast` when it happens. For full-detail rendering, run on the machine directly with a working GPU driver. Lowering `Vertebra Transparency` or turning `Planes Off` also reduces the load.

### A Planned Screw Is Missing

The planner skips a side when it finds no acceptable trajectory — most often none within the **Accepted breach** grade (no breach at all by default) — for a narrow pedicle, also when the screw would breach medially or craniocaudally (5.6). The auto-screw status line names every skipped side after "No screw planned:", and the log records the reason. Check the segmentation, then place or edit the screw manually; loosening **Accepted breach** or ticking **Place narrow screws even if not contained** (5.5) is a deliberate safety trade-off, not a fix.

### Screws Are Not Parallel to a Fractured Endplate

If a level's superior surface is broken by a compression fracture or a Schmorl node, the planner may aim that level's screw along a neighbouring level's endplate instead of its own — see "Endplate reference for a rough fit" (5.5). Expand the Review page's warning line (for example "⚠ 1 safety · 2 image", 5.9) and look under **Image** for an "Endplate reference: …" warning, or "Upper endplate unavailable; …" ("used horizontal sagittal trajectory" from the Legacy planner, "sagittal angle searched around the pedicle axis" from the Optimizer). The Endplate row in the Review page's Details section does not spell out `own`/`neighbours`/`none` in words: `own` reads a plain angle ("+2.3°"); `neighbours` reads the angle with the borrowed level(s) named ("+2.3° vs T12, L3", also in the tooltip); `none` reads "--" because there is no reference left to measure against. The literal `own` / `neighbours` / `none` value is exported as the CSV `endplate_reference` column (9). This is expected behaviour for a level whose own fit is too rough to trust, not a bug — confirm the trajectory on the sagittal view either way.

### Startup Problem

```bash
./scripts/run_app.sh --check
```

Log location depends on how the application is running:

- **Source build (running from `python main.py` or `run_app.sh`)**: `logs/app.log` inside the project directory.
- **Packaged build on macOS**: `~/Library/Logs/PedicleScrewSimulator/app.log`.
- **Packaged build on Windows**: `%LOCALAPPDATA%\PedicleScrewSimulator\logs\app.log`.

Inspect the last lines of the relevant file, for example:

```bash
tail -100 logs/app.log
```

```powershell
Get-Content "$env:LOCALAPPDATA\PedicleScrewSimulator\logs\app.log" -Tail 100
```

When reporting a problem, include the platform, Python version, steps to reproduce, and a redacted log excerpt. Do not attach clinical data.

## 11. Version, Credits, and Citation

Open **Help → About Pedicle Screw Simulator** to view the installed version, creator, affiliation, email, website, source repository, MIT License, and research-use notice.

- Creator: Sang-Min Park, MD, Ph.D.
- Organization: Seoul National University Bundang Hospital
- Academic affiliation: Seoul National University College of Medicine
- Website: [https://sangmin.me](https://sangmin.me)
- Citation: see [`CITATION.cff`](../CITATION.cff)
- Release history: see [`CHANGELOG.md`](../CHANGELOG.md)

## 12. Validating Plans

`scripts/validate_plans.py` compares a predicted plan (automatic planner output, a trainee plan, ...) against a reference plan (an expert plan, ground truth) using the deviation measures reported in the pedicle-screw planning literature: entry- and tip-point mean absolute deviation (MAD), the 3D angle between screw axes, convergence and craniocaudal angle deltas, diameter and length agreement (Bland-Altman bias and limits of agreement), pedicle-centre offset, and screw-volume Dice overlap.

Run it from the repository root, outside the desktop app, with two saved plan JSON files:

```bash
python scripts/validate_plans.py --pred pred_plan.json --ref ref_plan.json --out report
```

This prints the cohort summary (`key: value` lines) to the console and writes:

- `report.csv` — one row per matched screw, with `level, side, head_mad_mm, tip_mad_mm, axis_angle_deg, convergence_delta_deg, craniocaudal_delta_deg, diameter_delta_mm, length_delta_mm, pedicle_center_offset_mm, dice`.
- `report.json` — the cohort summary (matched/unmatched counts, MAD and axis-angle mean/SD, diameter and length bias with 95% limits of agreement, mean Dice).

Screws are matched between the two plans by vertebra level and side; use `--voxel-mm` to change the rasterisation grid used for the Dice computation (default `0.5` mm; coarser grids run faster but slightly underestimate overlap for very long or thin screws).

**Interpreting the numbers.** There is no universal pass/fail threshold — read the summary against the spread reported for human raters. In the inter-rater agreement literature (Scherer 2022), independent expert planners on the same cases differ by a mean of about 4.9 mm at the entry point and 4.4 mm at the tip, with a mean axis-angle difference of about 5.3°. A predicted plan that falls within roughly this range of a reference plan is consistent with inter-observer variability; deviations well beyond it warrant closer review of the planner output or the reference plan itself.

### 12.1 Comparing the Planning Defaults

`scripts/compare_planning_defaults.py` shows, on your own study, what the 0.2.4 planning defaults change. It analyses the pedicles once and runs the automatic planner twice on the same analyses: **previous** (grade B and the narrow placement option enabled) and **current** (the shipped defaults). Both runs use the current grade and medial wall limits. It is a report, not a validation: it exits with 0 whatever it finds, and prints vertebra levels and numbers only (no path or DICOM metadata).

```bash
python scripts/compare_planning_defaults.py --ct <ct> --mask <vertebra mask> [--pedicle-mask <pedicle mask>] [--levels L3,L4] [--csv out.csv]
```

Each row is one level and side. `PREVIOUS` and `CURRENT` read `placed <diameter>x<length> <grade> med <mm> lat <mm>` (medial and lateral breach) or `skipped: <reason>`. `CHANGE` is `same`, `smaller screw`, `now skipped`, `now placed` or `different trajectory`. The summary gives the screws placed under each setting and groups newly skipped sides by reason.

"Previous" is an approximation: 0.2.3 also accepted a canal-side (medial) breach on normal-width screws placed by the legacy planner, which can no longer be switched on, so such a side may appear as skipped or moved.
