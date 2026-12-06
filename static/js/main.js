/**
 * AnemiaScan AI — Refined Application Client Script
 * Handles mobile nav, upload preview & validation, modality-model sync,
 * lightbox zoom, toasts, and interactive Canvas bar charts.
 */

document.addEventListener("DOMContentLoaded", function () {
  // 1. Mobile Header Navigation Toggle
  const navToggleBtn = document.getElementById("nav-toggle-btn");
  const navLinks = document.getElementById("primary-nav-links");
  if (navToggleBtn && navLinks) {
    navToggleBtn.addEventListener("click", () => {
      const open = navLinks.classList.toggle("open");
      navToggleBtn.setAttribute("aria-expanded", open ? "true" : "false");
    });
  }

  // 2. Toast Notifications
  const toastStack = document.getElementById("toast-stack");
  window.showToast = function (message, type = "info") {
    if (!toastStack) return;
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.setAttribute("role", "status");
    const span = document.createElement("span");
    span.textContent = message;
    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.textContent = "×";
    closeBtn.setAttribute("aria-label", "Dismiss notification");
    closeBtn.style.cssText = "background:transparent;border:none;color:inherit;font-size:1.1rem;cursor:pointer;line-height:1;";
    closeBtn.addEventListener("click", () => toast.remove());
    toast.appendChild(span);
    toast.appendChild(closeBtn);
    toastStack.appendChild(toast);
    setTimeout(() => { if (toast.parentNode) toast.remove(); }, 4000);
  };

  // 3. Shared Hover Tooltip
  let globalTooltip = document.getElementById("global-tooltip");
  if (!globalTooltip) {
    globalTooltip = document.createElement("div");
    globalTooltip.id = "global-tooltip";
    globalTooltip.className = "chart-tooltip";
    document.body.appendChild(globalTooltip);
  }
  window.showFloatingTooltip = function (x, y, htmlContent) {
    globalTooltip.innerHTML = htmlContent;
    globalTooltip.classList.add("visible");
    const pad = 12;
    const rect = globalTooltip.getBoundingClientRect();
    let left = x + pad;
    let top = y + pad;
    if (left + rect.width > window.innerWidth - 10) left = x - rect.width - pad;
    if (top + rect.height > window.innerHeight - 10) top = y - rect.height - pad;
    globalTooltip.style.left = Math.max(8, left) + "px";
    globalTooltip.style.top = Math.max(8, top) + "px";
  };
  window.hideFloatingTooltip = function () {
    globalTooltip.classList.remove("visible");
  };

  // 4. Image Lightbox Zoom Modal
  const lightbox = document.getElementById("image-lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxTitle = document.getElementById("lightbox-title");
  const lightboxClose = document.getElementById("lightbox-close");
  const zoomInBtn = document.getElementById("lightbox-zoom-in");
  const zoomOutBtn = document.getElementById("lightbox-zoom-out");
  const zoomResetBtn = document.getElementById("lightbox-zoom-reset");
  let currentZoom = 1;

  function setZoom(val) {
    currentZoom = Math.min(2.5, Math.max(0.75, val));
    if (lightboxImg) {
      lightboxImg.style.transform = `scale(${currentZoom})`;
      lightboxImg.style.transformOrigin = "top center";
    }
  }
  window.openLightbox = function (src, title) {
    if (!lightbox || !lightboxImg) return;
    lightboxImg.src = src;
    lightboxImg.alt = title || "Enlarged Visualization";
    if (lightboxTitle) lightboxTitle.textContent = title || "Visualization Inspector";
    setZoom(1);
    lightbox.classList.add("active");
  };
  function closeLightbox() {
    if (lightbox) lightbox.classList.remove("active");
    setZoom(1);
  }
  document.addEventListener("click", (e) => {
    const wrap = e.target.closest(".zoomable-wrap");
    if (wrap) {
      const img = wrap.querySelector("img");
      if (img && img.src) window.openLightbox(img.src, wrap.dataset.zoomTitle || img.alt);
    }
  });
  if (lightboxClose) lightboxClose.addEventListener("click", closeLightbox);
  if (lightbox) lightbox.addEventListener("click", (e) => { if (e.target === lightbox) closeLightbox(); });
  if (zoomInBtn) zoomInBtn.addEventListener("click", () => setZoom(currentZoom + 0.25));
  if (zoomOutBtn) zoomOutBtn.addEventListener("click", () => setZoom(currentZoom - 0.25));
  if (zoomResetBtn) zoomResetBtn.addEventListener("click", () => setZoom(1));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeLightbox(); });

  // 5. Modality & Model Configuration Synchronization (Prediction Page)
  const modalitySelect = document.getElementById("modality-select");
  const modelSelect = document.getElementById("model-select");
  const modelTypeBadge = document.getElementById("model-type-badge");
  const modelAdvisoryNote = document.getElementById("model-advisory-note");

  const modelOptions = {
    eye_conjunctiva: [
      { id: "logistic_regression", name: "Logistic Regression (Recommended Classical ML)", type: "Classical ML", note: "Highest Eye Balanced Accuracy (67.6%) and 71.7% Anemia sensitivity with calibrated linear SHAP support." },
      { id: "custom_cnn", name: "Custom 4-Block CNN (Recommended Deep Learning)", type: "Deep Learning", note: "Highest Anemia Sensitivity (76.7%) across all Eye models with Grad-CAM & LayerCAM explanations." },
      { id: "svm", name: "Support Vector Machine - RBF (Classical ML)", type: "Classical ML", note: "Balanced RBF hyperplane (61.7% sens); note Platt predict_proba is uncalibrated relative to hyperplane." },
      { id: "resnet18", name: "Pretrained ResNet-18 (Deep Learning)", type: "Deep Learning", note: "High specificity (84.0%) but conservative Anemia sensitivity (40.0%) on Eye test set." },
      { id: "decision_tree", name: "Decision Tree (Classical ML — Discrete Leaf Confidence)", type: "Classical ML", note: "Depth-5 tree (22 leaves); distinct images landing in the same leaf output identical empirical leaf ratios." },
      { id: "random_forest", name: "Random Forest (Classical ML — Low Recall Warning: 6.7%)", type: "Classical ML", note: "High ROC-AUC (0.771) but severe minority under-prediction at 0.50 cutoff (6.7% Anemia recall; 56/60 FN)." },
      { id: "knn", name: "K-Nearest Neighbors - k=15 (Classical ML — Low Recall Warning: 5.0%)", type: "Classical ML", note: "Unweighted k=15 neighbors favor majority Non-Anemia class (5.0% Anemia recall; 57/60 FN)." }
    ],
    palmar_pallor: [
      { id: "logistic_regression", name: "Logistic Regression (Recommended Classical ML)", type: "Classical ML", note: "Best verified Palm model (71.2% Balanced Accuracy, 71.2% Sensitivity, 71.2% Specificity). Deep Learning unsupported for Palm." },
      { id: "svm", name: "Support Vector Machine - RBF (Classical ML)", type: "Classical ML", note: "Balanced hyperplane (70.9% Bal Acc, 66.7% sens); Platt P(Anemia) may read <50% even when predicting ANEMIC. Deep Learning unsupported." },
      { id: "decision_tree", name: "Decision Tree (Classical ML — Discrete Leaf Confidence)", type: "Classical ML", note: "Depth-5 tree (26 leaves); distinct images in the same leaf share exact empirical leaf confidence (e.g., 83.09% at Leaf #23). Deep Learning unsupported." },
      { id: "random_forest", name: "Random Forest (Classical ML — Low Recall Warning: 4.5%)", type: "Classical ML", note: "Warning: 0.789 ROC-AUC but predicts NON-ANEMIC on 95.5% of anemic test palms (63/66 FN) at default threshold. Deep Learning unsupported." },
      { id: "knn", name: "K-Nearest Neighbors - k=15 (Classical ML — Low Recall Warning: 6.1%)", type: "Classical ML", note: "Warning: Predicts NON-ANEMIC on 93.9% of anemic test palms (62/66 FN) due to majority class density. Deep Learning unsupported." }
    ],
    nail_beds: [
      { id: "logistic_regression", name: "Logistic Regression (Experimental — 37.5% Test Recall)", type: "Classical ML", note: "Experimental modality (only 8 positive Anemia test images; best test ROC-AUC 0.483). Deep Learning unsupported for Nail Beds." },
      { id: "decision_tree", name: "Decision Tree (Experimental — Depth 3, 8 Leaves)", type: "Classical ML", note: "Experimental modality (25.0% test recall across 8 coarse leaves). Deep Learning unsupported for Nail Beds." },
      { id: "svm", name: "Support Vector Machine - RBF (Low Reliability: 0% Test Recall)", type: "Classical ML", note: "Warning: 0/8 Anemia test recall due to 29:1 class imbalance; requires additional positive training samples. Deep Learning unsupported." },
      { id: "random_forest", name: "Random Forest (Low Reliability: 0% Test Recall)", type: "Classical ML", note: "Warning: 0/8 Anemia test recall due to severe class imbalance. Deep Learning unsupported for Nail Beds." },
      { id: "knn", name: "K-Nearest Neighbors - k=15 (Low Reliability: 0% Test Recall)", type: "Classical ML", note: "Warning: 0/8 Anemia test recall; unweighted k=15 collapses to majority class. Deep Learning unsupported for Nail Beds." }
    ]
  };

  function updateModelOptions() {
    if (!modalitySelect || !modelSelect) return;
    const prevModel = modelSelect.dataset.selectedModel || modelSelect.value;
    const available = modelOptions[modalitySelect.value] || [];
    modelSelect.innerHTML = "";
    available.forEach((opt) => {
      const optionElem = document.createElement("option");
      optionElem.value = opt.id;
      optionElem.textContent = opt.name;
      optionElem.dataset.type = opt.type;
      optionElem.dataset.note = opt.note || "";
      modelSelect.appendChild(optionElem);
    });
    if (prevModel && available.some((o) => o.id === prevModel)) {
      modelSelect.value = prevModel;
    }
    delete modelSelect.dataset.selectedModel;
    updateBadge();
  }

  function updateBadge() {
    if (!modelSelect || !modelTypeBadge) return;
    const selected = modelSelect.options[modelSelect.selectedIndex];
    if (selected && selected.dataset.type) {
      modelTypeBadge.textContent = selected.dataset.type;
      modelTypeBadge.className = selected.dataset.type === "Deep Learning" ? "badge badge-primary" : "badge badge-secondary";
    }
    if (modelAdvisoryNote) {
      modelAdvisoryNote.textContent = (selected && selected.dataset.note) ? selected.dataset.note : "";
    }
  }

  if (modalitySelect && modelSelect) {
    modalitySelect.addEventListener("change", updateModelOptions);
    modelSelect.addEventListener("change", updateBadge);
    updateModelOptions();
  }

  // 6. Drag & Drop Image Upload + Preview + Validation
  const dropzone = document.getElementById("upload-dropzone");
  const fileInput = document.getElementById("file-input");
  const browseBtn = document.getElementById("browse-btn");
  const replaceBtn = document.getElementById("replace-btn");
  const removeBtn = document.getElementById("remove-btn");
  const previewContainer = document.getElementById("preview-container");
  const previewImage = document.getElementById("preview-image");
  const fileNameDisplay = document.getElementById("file-name-display");
  const fileSizeDisplay = document.getElementById("file-size-display");
  const uploadErrorBox = document.getElementById("upload-error-box");
  const uploadErrorText = document.getElementById("upload-error-text");

  function showUploadError(msg) {
    if (uploadErrorBox && uploadErrorText) {
      uploadErrorText.textContent = msg;
      uploadErrorBox.style.display = "flex";
    }
    window.showToast(msg, "error");
  }
  function hideUploadError() {
    if (uploadErrorBox) uploadErrorBox.style.display = "none";
  }
  function clearFile() {
    if (fileInput) fileInput.value = "";
    if (previewImage) previewImage.removeAttribute("src");
    if (previewContainer) previewContainer.style.display = "none";
    if (dropzone) dropzone.style.display = "block";
    if (fileNameDisplay) fileNameDisplay.textContent = "";
    if (fileSizeDisplay) fileSizeDisplay.textContent = "";
  }
  function handleFileSelect(file) {
    if (!file) return;
    hideUploadError();
    const validMimes = ["image/jpeg", "image/png", "image/jpg"];
    const hasValidExt = /\.(jpg|jpeg|png)$/i.test(file.name);
    if ((!validMimes.includes(file.type) && file.type !== "") || !hasValidExt) {
      showUploadError("Unsupported file format! Please select a JPG, JPEG, or PNG image.");
      clearFile();
      return;
    }
    if (file.size === 0) {
      showUploadError("Selected file is empty (0 bytes). Please choose a valid image.");
      clearFile();
      return;
    }
    if (file.size > 16 * 1024 * 1024) {
      showUploadError("File exceeds the 16 MB maximum limit. Please choose a smaller image.");
      clearFile();
      return;
    }
    const reader = new FileReader();
    reader.onload = function (e) {
      if (previewImage) previewImage.src = e.target.result;
      if (previewContainer) previewContainer.style.display = "block";
      if (dropzone) dropzone.style.display = "none";
      if (fileNameDisplay) fileNameDisplay.textContent = file.name;
      if (fileSizeDisplay) {
        const kb = file.size / 1024;
        fileSizeDisplay.textContent = kb >= 1024 ? `${(kb / 1024).toFixed(2)} MB` : `${kb.toFixed(1)} KB`;
      }
    };
    reader.readAsDataURL(file);
  }

  if (dropzone && fileInput) {
    dropzone.addEventListener("click", (e) => {
      if (e.target.closest("#browse-btn")) return;
      fileInput.click();
    });
    if (browseBtn) browseBtn.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); fileInput.click(); });
    if (replaceBtn) replaceBtn.addEventListener("click", (e) => { e.preventDefault(); fileInput.click(); });
    if (removeBtn) removeBtn.addEventListener("click", (e) => { e.preventDefault(); clearFile(); hideUploadError(); });
    dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        try { fileInput.files = e.dataTransfer.files; } catch (_) {}
        handleFileSelect(e.dataTransfer.files[0]);
      }
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files.length > 0) handleFileSelect(fileInput.files[0]);
    });
  }

  const analysisForm = document.getElementById("analysis-form");
  const submitBtn = document.getElementById("submit-btn");
  const submitBtnText = document.getElementById("submit-btn-text");
  const submitSpinner = document.getElementById("submit-spinner");

  if (analysisForm && submitBtn) {
    let isSubmitting = false;
    analysisForm.addEventListener("submit", function (e) {
      if (isSubmitting) {
        e.preventDefault();
        return;
      }
      if (!fileInput || !fileInput.files || fileInput.files.length === 0) {
        e.preventDefault();
        showUploadError("Please upload an eye, palm, or nail-tip image before clicking Analyze.");
        return;
      }
      isSubmitting = true;
      hideUploadError();
      submitBtn.disabled = true;
      if (submitBtnText) submitBtnText.textContent = "Analyzing Image...";
      if (submitSpinner) submitSpinner.style.display = "inline-block";
    });
  }

  // 7. Interactive Canvas Bar Chart Renderer
  window.renderGroupedBarChart = function (canvasId, labels, seriesList, options = {}) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !labels.length) return;
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.parentElement.getBoundingClientRect();
    const width = Math.max(300, rect.width);
    const height = Math.max(250, rect.height || 300);
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.scale(dpr, dpr);

    const pad = { top: 38, right: 18, bottom: 72, left: 48 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;
    ctx.clearRect(0, 0, width, height);

    let legX = pad.left;
    ctx.font = "600 11px Inter, sans-serif";
    seriesList.forEach((s) => {
      ctx.fillStyle = s.color;
      ctx.fillRect(legX, 10, 12, 12);
      ctx.fillStyle = "#334155";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(s.name, legX + 16, 16);
      legX += ctx.measureText(s.name).width + 32;
    });

    const maxVal = options.maxVal || 100;
    ctx.font = "500 11px Inter, sans-serif";
    for (let i = 0; i <= 5; i++) {
      const val = (maxVal / 5) * i;
      const y = pad.top + plotH - (val / maxVal) * plotH;
      ctx.strokeStyle = "rgba(15, 23, 42, 0.08)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.fillStyle = "#64748b";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(val.toFixed(0) + "%", pad.left - 8, y);
    }

    const hitBoxes = [];
    const groupW = plotW / labels.length;
    const barGap = 4;
    const usableGroupW = Math.min(groupW * 0.76, seriesList.length * 26);
    const barW = Math.max(6, (usableGroupW - barGap * (seriesList.length - 1)) / seriesList.length);

    labels.forEach((lbl, i) => {
      const groupCenter = pad.left + groupW * (i + 0.5);
      const startX = groupCenter - usableGroupW / 2;
      seriesList.forEach((s, si) => {
        const val = Number(s.values[i] || 0);
        const barH = (Math.min(maxVal, Math.max(0, val)) / maxVal) * plotH;
        const x = startX + si * (barW + barGap);
        const y = pad.top + plotH - barH;
        ctx.fillStyle = s.color;
        ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(x, y, barW, barH, [4, 4, 0, 0]);
        else ctx.rect(x, y, barW, barH);
        ctx.fill();
        hitBoxes.push({ x, y, w: barW, h: Math.max(barH, 10), label: lbl, series: s.name, val: val.toFixed(2) + "%" });
      });

      ctx.save();
      ctx.translate(groupCenter, pad.top + plotH + 12);
      ctx.rotate(labels.length > 5 ? -0.32 : 0);
      ctx.fillStyle = "#334155";
      ctx.font = "500 10.5px Inter, sans-serif";
      ctx.textAlign = labels.length > 5 ? "right" : "center";
      ctx.textBaseline = "top";
      ctx.fillText(lbl.length > 18 ? lbl.slice(0, 17) + "…" : lbl, 0, 0);
      ctx.restore();
    });

    canvas._hitBoxes = hitBoxes;
    if (!canvas._boundHover) {
      canvas._boundHover = true;
      canvas.addEventListener("mousemove", (e) => {
        const cRect = canvas.getBoundingClientRect();
        const mx = e.clientX - cRect.left;
        const my = e.clientY - cRect.top;
        const hit = (canvas._hitBoxes || []).find((b) => mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h);
        if (hit) {
          canvas.style.cursor = "pointer";
          window.showFloatingTooltip(e.clientX, e.clientY, `<strong>${hit.label}</strong><br>${hit.series}: <strong>${hit.val}</strong>`);
        } else {
          canvas.style.cursor = "default";
          window.hideFloatingTooltip();
        }
      });
      canvas.addEventListener("mouseleave", window.hideFloatingTooltip);
    }
  };
});
