/**
 * DIP Studio — Phase 3 Frontend Controller
 * Fetches backend goals, algorithms, and parameters from Flask API and
 * renders the interactive image-processing workspace without duplicating
 * any image-processing math in JavaScript.
 */

const CATEGORY_GROUPS = [
    {
        id: "all",
        label: "All",
        algorithms: null,
    },
    {
        id: "basic",
        label: "Basic Adjustments",
        algorithms: [
            "rgb_to_grayscale",
            "binary_threshold",
            "adjust_brightness",
            "contrast_stretching",
            "histogram_equalization",
            "gamma_correction",
        ],
    },
    {
        id: "noise_smoothing",
        label: "Noise & Smoothing",
        algorithms: ["median_filter", "average_filter"],
    },
    {
        id: "edge",
        label: "Edge Detection",
        algorithms: ["sobel_edge_detection", "laplacian_edge_detection"],
    },
    {
        id: "sharpening",
        label: "Sharpening",
        algorithms: ["butterworth_high_pass_sharpening"],
    },
    {
        id: "frequency",
        label: "Frequency Filters",
        algorithms: [
            "ideal_low_pass",
            "ideal_high_pass",
            "gaussian_low_pass",
            "gaussian_high_pass",
            "butterworth_low_pass",
            "butterworth_high_pass",
        ],
    },
    {
        id: "segmentation",
        label: "Segmentation",
        algorithms: ["edge_based_segmentation", "knn_color_segmentation"],
    },
];

const MAX_FILE_BYTES = 10 * 1024 * 1024;
const ALLOWED_TYPES = new Set(["image/jpeg", "image/png"]);
const ALLOWED_EXTENSIONS = /\.(jpe?g|png)$/i;

const state = {
    algorithms: [],
    algorithmsByName: new Map(),
    goals: [],
    goalsByName: new Map(),
    selectionMode: "goal", // "goal" | "filter"
    activeCategory: "all",
    selectedGoal: null,
    selectedAlgorithm: null,
    originalFile: null,
    originalDataUrl: null,
    originalMeta: null,
    workingBlob: null,
    workingSourceUrl: null,
    resultDataUrl: null,
    resultMeta: null,
    chainSteps: 0,
    viewMode: "side", // "side" | "split"
    isProcessing: false,
};

const el = {
    healthPill: document.getElementById("api-health-pill"),
    healthText: document.getElementById("api-health-text"),
    infoOpenBtn: document.getElementById("info-open-btn"),
    infoDialog: document.getElementById("project-info-dialog"),
    infoCloseBtn: document.getElementById("info-close-btn"),

    dropZone: document.getElementById("drop-zone"),
    imageInput: document.getElementById("image-input"),
    imageMetaCard: document.getElementById("image-meta-card"),
    sourceThumb: document.getElementById("source-thumb"),
    metaFilename: document.getElementById("meta-filename"),
    metaSpecs: document.getElementById("meta-specs"),
    replaceImageBtn: document.getElementById("replace-image-btn"),
    removeImageBtn: document.getElementById("remove-image-btn"),
    addNoiseBtn: document.getElementById("add-noise-btn"),

    processForm: document.getElementById("process-form"),
    modeGoalBtn: document.getElementById("mode-goal-btn"),
    modeFilterBtn: document.getElementById("mode-filter-btn"),
    goalPickerGroup: document.getElementById("goal-picker-group"),
    goalSelect: document.getElementById("goal-select"),
    variantGroup: document.getElementById("variant-group"),
    variantPills: document.getElementById("variant-pills"),
    filterPickerGroup: document.getElementById("filter-picker-group"),
    algorithmSelect: document.getElementById("algorithm-select"),
    categoryTabs: document.getElementById("category-tabs"),
    operationDescription: document.getElementById("operation-description"),
    paramsFieldset: document.getElementById("params-fieldset"),
    paramsContainer: document.getElementById("params-container"),

    chainCheckbox: document.getElementById("chain-checkbox"),
    pipelineBadge: document.getElementById("pipeline-badge"),
    applyBtn: document.getElementById("apply-btn"),
    applyBtnLabel: document.getElementById("apply-btn-label"),
    resetResultBtn: document.getElementById("reset-result-btn"),

    viewSideBtn: document.getElementById("view-side-btn"),
    viewSplitBtn: document.getElementById("view-split-btn"),
    resultMetaBadge: document.getElementById("result-meta-badge"),
    downloadBtn: document.getElementById("download-btn"),
    resetWorkspaceBtn: document.getElementById("reset-workspace-btn"),

    statusBanner: document.getElementById("status-banner"),
    emptyState: document.getElementById("empty-state"),
    sideBySideView: document.getElementById("side-by-side-view"),
    origPaneInfo: document.getElementById("orig-pane-info"),
    originalPreview: document.getElementById("original-preview"),
    resultPaneTitle: document.getElementById("result-pane-title"),
    resultPaneInfo: document.getElementById("result-pane-info"),
    resultPlaceholder: document.getElementById("result-placeholder"),
    resultPreview: document.getElementById("result-preview"),
    loadingOverlay: document.getElementById("loading-overlay"),

    splitView: document.getElementById("split-view"),
    splitStage: document.getElementById("split-stage"),
    splitOriginalImg: document.getElementById("split-original-img"),
    splitResultImg: document.getElementById("split-result-img"),
    splitSlider: document.getElementById("split-slider"),
    splitPercent: document.getElementById("split-percent"),
};

function setStatus(message, type = "info") {
    if (!message) {
        el.statusBanner.hidden = true;
        el.statusBanner.textContent = "";
        el.statusBanner.className = "status-banner";
        return;
    }
    el.statusBanner.hidden = false;
    el.statusBanner.textContent = message;
    el.statusBanner.className = `status-banner ${type === "error" ? "is-error" : type === "success" ? "is-success" : ""}`.trim();
}

function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function syncSliderCSS(slider) {
    slider.style.setProperty("--attr-min", slider.min || "0");
    slider.style.setProperty("--attr-max", slider.max || "100");
    slider.style.setProperty("--control-value", slider.value);
}

async function dataUrlToBlob(dataUrl) {
    const res = await fetch(dataUrl);
    return res.blob();
}

/* ---------- Backend Bootstrap ---------- */

async function loadBackendCatalog() {
    try {
        const [healthRes, algsRes, goalsRes] = await Promise.all([
            fetch("/api/health"),
            fetch("/api/algorithms"),
            fetch("/api/goals"),
        ]);

        if (!healthRes.ok || !algsRes.ok || !goalsRes.ok) {
            throw new Error("Backend catalog request failed.");
        }

        const health = await healthRes.json();
        const algsData = await algsRes.json();
        const goalsData = await goalsRes.json();

        state.algorithms = algsData.algorithms || [];
        state.algorithmsByName = new Map(state.algorithms.map((a) => [a.name, a]));

        state.goals = goalsData.goals || [];
        state.goalsByName = new Map(state.goals.map((g) => [g.name, g]));

        el.healthPill.classList.add("is-online");
        el.healthPill.classList.remove("is-offline");
        el.healthText.textContent = `Backend Ready · ${health.algorithms_count} Filters · ${health.goals_count} Goals`;

        populateGoals();
        populateCategoryChips();
        populateAlgorithms();
        syncSelectionUI();
    } catch (err) {
        el.healthPill.classList.add("is-offline");
        el.healthPill.classList.remove("is-online");
        el.healthText.textContent = "Backend Unreachable";
        setStatus(`Could not load algorithms from backend: ${err.message}`, "error");
    }
}

/* ---------- Operation & Parameter Rendering ---------- */

function populateGoals() {
    el.goalSelect.innerHTML = "";
    for (const goal of state.goals) {
        const opt = document.createElement("option");
        opt.value = goal.name;
        opt.textContent = goal.label;
        el.goalSelect.appendChild(opt);
    }
    if (state.goals.length > 0) {
        state.selectedGoal = state.goals[0].name;
        el.goalSelect.value = state.selectedGoal;
        state.selectedAlgorithm = state.goals[0].default_algorithm;
    }
}

function populateCategoryChips() {
    el.categoryTabs.innerHTML = "";
    for (const group of CATEGORY_GROUPS) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `chip-btn ${group.id === state.activeCategory ? "is-active" : ""}`.trim();
        btn.textContent = group.label;
        btn.addEventListener("click", () => {
            state.activeCategory = group.id;
            populateCategoryChips();
            populateAlgorithms();
            syncSelectionUI();
        });
        el.categoryTabs.appendChild(btn);
    }
}

function populateAlgorithms() {
    el.algorithmSelect.innerHTML = "";
    const groupsToShow =
        state.activeCategory === "all"
            ? CATEGORY_GROUPS.filter((g) => g.id !== "all")
            : CATEGORY_GROUPS.filter((g) => g.id === state.activeCategory);

    let firstAvailable = null;
    for (const group of groupsToShow) {
        const optgroup = document.createElement("optgroup");
        optgroup.label = group.label;

        for (const algName of group.algorithms) {
            const alg = state.algorithmsByName.get(algName);
            if (!alg) continue;
            if (!firstAvailable) firstAvailable = alg.name;
            const opt = document.createElement("option");
            opt.value = alg.name;
            opt.textContent = alg.label;
            optgroup.appendChild(opt);
        }

        if (optgroup.children.length > 0) {
            el.algorithmSelect.appendChild(optgroup);
        }
    }

    if (
        state.selectionMode === "filter" &&
        (!state.selectedAlgorithm || !el.algorithmSelect.querySelector(`option[value="${state.selectedAlgorithm}"]`))
    ) {
        state.selectedAlgorithm = firstAvailable;
    }

    if (state.selectedAlgorithm && el.algorithmSelect.querySelector(`option[value="${state.selectedAlgorithm}"]`)) {
        el.algorithmSelect.value = state.selectedAlgorithm;
    }
}

function renderGoalVariants(goal) {
    if (!goal || goal.algorithms.length <= 1) {
        el.variantGroup.hidden = true;
        el.variantPills.innerHTML = "";
        return;
    }

    el.variantGroup.hidden = false;
    el.variantPills.innerHTML = "";

    for (const algName of goal.algorithms) {
        const alg = state.algorithmsByName.get(algName);
        if (!alg) continue;

        const label = document.createElement("label");
        const isSelected = state.selectedAlgorithm === algName;
        label.className = `variant-pill ${isSelected ? "is-selected" : ""}`.trim();

        const radio = document.createElement("input");
        radio.type = "radio";
        radio.name = "variant";
        radio.value = algName;
        radio.checked = isSelected;
        radio.addEventListener("change", () => {
            state.selectedAlgorithm = algName;
            renderGoalVariants(goal);
            renderAlgorithmDetails();
        });

        const text = document.createElement("span");
        text.textContent = alg.label;

        label.appendChild(radio);
        label.appendChild(text);
        el.variantPills.appendChild(label);
    }
}

function renderParameters(alg) {
    el.paramsContainer.innerHTML = "";
    const params = alg ? alg.parameters || [] : [];

    if (params.length === 0) {
        el.paramsFieldset.hidden = true;
        return;
    }

    el.paramsFieldset.hidden = false;

    for (const param of params) {
        const wrapper = document.createElement("div");
        wrapper.className = "param-item";

        const top = document.createElement("div");
        top.className = "param-top";

        const label = document.createElement("label");
        const inputId = `param-${param.name}`;
        label.setAttribute("for", inputId);
        label.textContent = param.name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

        const readout = document.createElement("span");
        readout.className = "mono-value";
        readout.id = `${inputId}-readout`;
        readout.textContent = String(param.default);

        top.appendChild(label);
        top.appendChild(readout);

        const slider = document.createElement("input");
        slider.type = "range";
        slider.id = inputId;
        slider.name = param.name;
        slider.min = String(param.min);
        slider.max = String(param.max);
        slider.step = String(param.step ?? (param.type === "float" ? 0.1 : 1));
        slider.value = String(param.default);
        slider.dataset.paramType = param.type;
        syncSliderCSS(slider);

        slider.addEventListener("input", () => {
            readout.textContent = slider.value;
            syncSliderCSS(slider);
        });

        const bounds = document.createElement("div");
        bounds.className = "param-bounds";
        bounds.innerHTML = `<span>${param.min}</span><span>${param.max}</span>`;

        wrapper.appendChild(top);
        wrapper.appendChild(slider);
        wrapper.appendChild(bounds);
        el.paramsContainer.appendChild(wrapper);
    }
}

function renderAlgorithmDetails() {
    const alg = state.algorithmsByName.get(state.selectedAlgorithm);
    if (state.selectionMode === "goal") {
        const goal = state.goalsByName.get(state.selectedGoal);
        const goalDesc = goal ? goal.description : "";
        const algDesc = alg ? alg.description : "";
        el.operationDescription.textContent = algDesc ? `${goalDesc} (${algDesc})` : goalDesc;
    } else {
        el.operationDescription.textContent = alg ? alg.description : "";
    }
    renderParameters(alg);
}

function syncSelectionUI() {
    const isGoal = state.selectionMode === "goal";
    el.modeGoalBtn.classList.toggle("is-active", isGoal);
    el.modeGoalBtn.setAttribute("aria-pressed", String(isGoal));
    el.modeFilterBtn.classList.toggle("is-active", !isGoal);
    el.modeFilterBtn.setAttribute("aria-pressed", String(!isGoal));

    el.goalPickerGroup.hidden = !isGoal;
    el.filterPickerGroup.hidden = isGoal;

    if (isGoal) {
        const goal = state.goalsByName.get(state.selectedGoal);
        if (goal) {
            if (!goal.algorithms.includes(state.selectedAlgorithm)) {
                state.selectedAlgorithm = goal.default_algorithm;
            }
            renderGoalVariants(goal);
        }
    } else {
        el.variantGroup.hidden = true;
        if (el.algorithmSelect.value) {
            state.selectedAlgorithm = el.algorithmSelect.value;
        }
    }

    renderAlgorithmDetails();
}

/* ---------- Image Upload & Workspace State ---------- */

function validateUploadFile(file) {
    if (!file) return "Please select an image file.";
    const validType = ALLOWED_TYPES.has(file.type) || ALLOWED_EXTENSIONS.test(file.name);
    if (!validType) {
        return "Unsupported file format. Please upload a valid JPG or PNG image.";
    }
    if (file.size <= 0) {
        return "The selected file is empty.";
    }
    if (file.size > MAX_FILE_BYTES) {
        return "File exceeds the 10 MB upload limit.";
    }
    return null;
}

function loadSelectedFile(file) {
    const validationError = validateUploadFile(file);
    if (validationError) {
        setStatus(validationError, "error");
        return;
    }

    const reader = new FileReader();
    reader.onload = () => {
        const dataUrl = reader.result;
        const probe = new Image();
        probe.onload = () => {
            state.originalFile = file;
            state.originalDataUrl = dataUrl;
            state.originalMeta = {
                width: probe.naturalWidth,
                height: probe.naturalHeight,
                sizeText: formatBytes(file.size),
                ext: file.name.split(".").pop().toUpperCase(),
            };
            state.workingBlob = file;
            state.workingSourceUrl = null;
            state.resultDataUrl = null;
            state.resultMeta = null;
            state.chainSteps = 0;
            el.chainCheckbox.checked = false;

            updateWorkspaceUI();
            setStatus(`Loaded "${file.name}" (${probe.naturalWidth} × ${probe.naturalHeight} px). Choose an operation and click Apply.`, "info");
        };
        probe.onerror = () => {
            setStatus("Could not decode the selected image. Please choose a valid JPG or PNG.", "error");
        };
        probe.src = dataUrl;
    };
    reader.readAsDataURL(file);
}

function updateWorkspaceUI() {
    const hasImage = Boolean(state.originalFile);
    const hasResult = Boolean(state.resultDataUrl);

    el.dropZone.hidden = hasImage;
    el.imageMetaCard.hidden = !hasImage;

    el.emptyState.hidden = hasImage;
    el.sideBySideView.hidden = !hasImage || state.viewMode !== "side";
    el.splitView.hidden = !hasImage || state.viewMode !== "split" || !hasResult;

    el.applyBtn.disabled = !hasImage || state.isProcessing || !state.selectedAlgorithm;
    el.resetWorkspaceBtn.disabled = !hasImage || state.isProcessing;
    el.resetResultBtn.disabled = !hasResult || state.isProcessing;
    el.downloadBtn.disabled = !hasResult || state.isProcessing;
    el.viewSplitBtn.disabled = !hasResult;
    el.chainCheckbox.disabled = !hasResult || state.isProcessing;

    if (!hasResult && state.viewMode === "split") {
        state.viewMode = "side";
        el.sideBySideView.hidden = !hasImage;
        el.splitView.hidden = true;
    }

    el.viewSideBtn.classList.toggle("is-active", state.viewMode === "side");
    el.viewSideBtn.setAttribute("aria-pressed", String(state.viewMode === "side"));
    el.viewSplitBtn.classList.toggle("is-active", state.viewMode === "split");
    el.viewSplitBtn.setAttribute("aria-pressed", String(state.viewMode === "split"));

    if (hasImage && state.originalMeta) {
        el.sourceThumb.src = state.originalDataUrl;
        el.metaFilename.textContent = state.originalFile.name;
        el.metaSpecs.textContent = `${state.originalMeta.width} × ${state.originalMeta.height} · ${state.originalMeta.ext} · ${state.originalMeta.sizeText}`;

        const displayOrigUrl = state.originalDataUrl;
        el.originalPreview.src = displayOrigUrl;
        el.origPaneInfo.textContent = `${state.originalMeta.width}×${state.originalMeta.height}`;
    }

    if (hasResult && state.resultMeta) {
        el.resultPlaceholder.hidden = true;
        el.resultPreview.hidden = false;
        el.resultPreview.src = state.resultDataUrl;
        el.resultPaneInfo.textContent = `${state.resultMeta.width}×${state.resultMeta.height} · ${state.resultMeta.mode}`;
        el.resultMetaBadge.hidden = false;
        el.resultMetaBadge.textContent = `${state.resultMeta.algorithmLabel} · ${state.resultMeta.width}×${state.resultMeta.height} · ${state.resultMeta.mode}`;

        el.splitOriginalImg.src = state.originalDataUrl;
        el.splitResultImg.src = state.resultDataUrl;
    } else {
        el.resultPlaceholder.hidden = false;
        el.resultPreview.hidden = true;
        el.resultPreview.removeAttribute("src");
        el.resultPaneInfo.textContent = "";
        el.resultMetaBadge.hidden = true;
    }

    if (state.chainSteps > 0) {
        el.pipelineBadge.hidden = false;
        el.pipelineBadge.textContent = `${state.chainSteps} step${state.chainSteps > 1 ? "s" : ""}`;
    } else {
        el.pipelineBadge.hidden = true;
    }

    el.loadingOverlay.hidden = !state.isProcessing;
    el.applyBtnLabel.textContent = state.isProcessing ? "Processing..." : "Apply Filter";
}

function collectCurrentParams() {
    const params = {};
    const alg = state.algorithmsByName.get(state.selectedAlgorithm);
    if (!alg) return params;

    for (const spec of alg.parameters || []) {
        const input = document.getElementById(`param-${spec.name}`);
        if (!input) continue;
        const num = spec.type === "int" ? parseInt(input.value, 10) : parseFloat(input.value);
        if (Number.isNaN(num) || num < spec.min || num > spec.max) {
            throw new Error(`Parameter "${spec.name}" must be between ${spec.min} and ${spec.max}.`);
        }
        params[spec.name] = num;
    }
    return params;
}

/* ---------- Backend Processing Requests ---------- */

async function parseApiResponse(response) {
    const rawText = await response.text();
    let data = null;
    try {
        data = rawText ? JSON.parse(rawText) : null;
    } catch {
        data = null;
    }
    if (!response.ok || !data || !data.success) {
        const message =
            (data && data.error) ||
            (response.status === 413
                ? "Uploaded image exceeds the server size limit."
                : `Server returned HTTP ${response.status}.`);
        throw new Error(message);
    }
    return data;
}

async function submitProcessing(event) {
    event.preventDefault();
    if (!state.originalFile || state.isProcessing) return;

    let params;
    try {
        params = collectCurrentParams();
    } catch (err) {
        setStatus(err.message, "error");
        return;
    }

    state.isProcessing = true;
    setStatus("");
    updateWorkspaceUI();

    try {
        const useChained = el.chainCheckbox.checked && state.resultDataUrl;
        const imageBlob = useChained
            ? await dataUrlToBlob(state.resultDataUrl)
            : state.workingBlob || state.originalFile;
        const filename = useChained ? "chained.png" : state.originalFile.name;

        const formData = new FormData();
        formData.append("image", imageBlob, filename);

        if (state.selectionMode === "goal" && state.selectedGoal) {
            formData.append("goal", state.selectedGoal);
            if (state.selectedAlgorithm) {
                formData.append("algorithm", state.selectedAlgorithm);
            }
        } else {
            formData.append("algorithm", state.selectedAlgorithm);
        }
        formData.append("params", JSON.stringify(params));

        const response = await fetch("/api/process", {
            method: "POST",
            body: formData,
        });
        const data = await parseApiResponse(response);

        const algMeta = state.algorithmsByName.get(data.algorithm);
        state.resultDataUrl = data.result.data_url;
        state.resultMeta = {
            width: data.result.width,
            height: data.result.height,
            mode: data.result.mode,
            algorithm: data.algorithm,
            algorithmLabel: algMeta ? algMeta.label : data.algorithm,
        };
        state.chainSteps = useChained ? state.chainSteps + 1 : 1;

        setStatus(
            `Applied ${state.resultMeta.algorithmLabel} (${data.result.width} × ${data.result.height}, mode ${data.result.mode}).`,
            "success"
        );
    } catch (err) {
        setStatus(err.message, "error");
    } finally {
        state.isProcessing = false;
        updateWorkspaceUI();
    }
}

async function injectSaltPepperNoise() {
    if (!state.originalFile || state.isProcessing) return;

    state.isProcessing = true;
    setStatus("");
    updateWorkspaceUI();

    try {
        const formData = new FormData();
        formData.append("image", state.originalFile, state.originalFile.name);
        formData.append("amount", "0.06");

        const response = await fetch("/api/noise", {
            method: "POST",
            body: formData,
        });
        const data = await parseApiResponse(response);

        state.resultDataUrl = data.result.data_url;
        state.resultMeta = {
            width: data.result.width,
            height: data.result.height,
            mode: data.result.mode,
            algorithm: "salt_and_pepper_noise",
            algorithmLabel: "Salt & Pepper Noise (6%)",
        };
        state.chainSteps = 1;
        el.chainCheckbox.checked = true;

        setStatus("Added 6% salt-and-pepper noise to the result. Try applying Median Filter with chaining enabled!", "success");
    } catch (err) {
        setStatus(err.message, "error");
    } finally {
        state.isProcessing = false;
        updateWorkspaceUI();
    }
}

function resetResultToOriginal() {
    state.resultDataUrl = null;
    state.resultMeta = null;
    state.chainSteps = 0;
    el.chainCheckbox.checked = false;
    state.viewMode = "side";
    updateWorkspaceUI();
    setStatus("Result cleared. Showing original uploaded image.", "info");
}

function resetWorkspace() {
    state.originalFile = null;
    state.originalDataUrl = null;
    state.originalMeta = null;
    state.workingBlob = null;
    state.resultDataUrl = null;
    state.resultMeta = null;
    state.chainSteps = 0;
    state.viewMode = "side";
    el.imageInput.value = "";
    el.chainCheckbox.checked = false;
    updateWorkspaceUI();
    setStatus("");
}

function downloadProcessedImage() {
    if (!state.resultDataUrl) return;
    const baseName = state.originalFile
        ? state.originalFile.name.replace(/\.[^.]+$/, "")
        : "image";
    const suffix = state.resultMeta ? state.resultMeta.algorithm : "processed";
    const link = document.createElement("a");
    link.href = state.resultDataUrl;
    link.download = `${baseName}_${suffix}.png`;
    document.body.appendChild(link);
    link.click();
    link.remove();
}

/* ---------- Event Wiring ---------- */

function bindEvents() {
    // Drag & Drop + File Picker
    el.dropZone.addEventListener("click", () => el.imageInput.click());
    el.dropZone.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            el.imageInput.click();
        }
    });

    el.dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        el.dropZone.classList.add("is-dragover");
    });

    el.dropZone.addEventListener("dragleave", () => {
        el.dropZone.classList.remove("is-dragover");
    });

    el.dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        el.dropZone.classList.remove("is-dragover");
        const droppedFile = e.dataTransfer?.files?.[0];
        if (droppedFile) loadSelectedFile(droppedFile);
    });

    el.imageInput.addEventListener("change", () => {
        const file = el.imageInput.files?.[0];
        if (file) loadSelectedFile(file);
    });

    el.replaceImageBtn.addEventListener("click", () => el.imageInput.click());
    el.removeImageBtn.addEventListener("click", resetWorkspace);
    el.addNoiseBtn.addEventListener("click", injectSaltPepperNoise);

    // Selection Mode
    el.modeGoalBtn.addEventListener("click", () => {
        state.selectionMode = "goal";
        syncSelectionUI();
    });

    el.modeFilterBtn.addEventListener("click", () => {
        state.selectionMode = "filter";
        syncSelectionUI();
    });

    el.goalSelect.addEventListener("change", () => {
        state.selectedGoal = el.goalSelect.value;
        const goal = state.goalsByName.get(state.selectedGoal);
        if (goal) {
            state.selectedAlgorithm = goal.default_algorithm;
        }
        syncSelectionUI();
    });

    el.algorithmSelect.addEventListener("change", () => {
        state.selectedAlgorithm = el.algorithmSelect.value;
        renderAlgorithmDetails();
    });

    // Processing & Workspace Actions
    el.processForm.addEventListener("submit", submitProcessing);
    el.resetResultBtn.addEventListener("click", resetResultToOriginal);
    el.resetWorkspaceBtn.addEventListener("click", resetWorkspace);
    el.downloadBtn.addEventListener("click", downloadProcessedImage);

    // Comparison View Switch & Split Slider
    el.viewSideBtn.addEventListener("click", () => {
        state.viewMode = "side";
        updateWorkspaceUI();
    });

    el.viewSplitBtn.addEventListener("click", () => {
        if (!state.resultDataUrl) return;
        state.viewMode = "split";
        updateWorkspaceUI();
    });

    syncSliderCSS(el.splitSlider);
    el.splitSlider.addEventListener("input", () => {
        const pct = `${el.splitSlider.value}%`;
        el.splitStage.style.setProperty("--split-pos", pct);
        el.splitPercent.textContent = pct;
        syncSliderCSS(el.splitSlider);
    });

    // Info Dialog
    el.infoOpenBtn.addEventListener("click", () => el.infoDialog.showModal());
    el.infoCloseBtn.addEventListener("click", () => el.infoDialog.close());
    el.infoDialog.addEventListener("click", (e) => {
        if (e.target === el.infoDialog) el.infoDialog.close();
    });
}

bindEvents();
loadBackendCatalog();
