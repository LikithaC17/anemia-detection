/**
 * Customizable & Draggable Dashboard Engine (Powered by SortableJS)
 * Enables cross-row and cross-column widget rearrangement, layout persistence
 * via localStorage, and non-destructive Reset Layout without breaking charts or controls.
 */

(function () {
  window.initCustomizableDashboard = function (cfg) {
    const grid = document.getElementById(cfg.gridId);
    if (!grid || typeof Sortable === "undefined") return null;

    const customizeBtn = document.getElementById(cfg.customizeBtnId);
    const saveBtn = document.getElementById(cfg.saveBtnId);
    const resetBtn = document.getElementById(cfg.resetBtnId);
    const statusBadge = document.getElementById(cfg.statusBadgeId);

    // 1. Capture factory default widget order
    const defaultOrder = Array.from(grid.children)
      .map((el) => el.dataset.widgetId)
      .filter(Boolean);

    function applyOrder(orderIds) {
      if (!Array.isArray(orderIds) || orderIds.length === 0) return;
      const byId = {};
      Array.from(grid.children).forEach((el) => {
        if (el.dataset.widgetId) byId[el.dataset.widgetId] = el;
      });
      const frag = document.createDocumentFragment();
      const placed = new Set();
      orderIds.forEach((id) => {
        if (byId[id]) {
          frag.appendChild(byId[id]);
          placed.add(id);
        }
      });
      // Append any widgets not listed in saved order (forward compatibility)
      defaultOrder.forEach((id) => {
        if (!placed.has(id) && byId[id]) {
          frag.appendChild(byId[id]);
        }
      });
      grid.appendChild(frag);
      window.dispatchEvent(new CustomEvent("dashboardlayoutchanged", { detail: { gridId: cfg.gridId } }));
    }

    function getCurrentOrder() {
      return Array.from(grid.children)
        .map((el) => el.dataset.widgetId)
        .filter(Boolean);
    }

    function persistCurrentLayout(showNotification) {
      try {
        const order = getCurrentOrder();
        localStorage.setItem(cfg.storageKey, JSON.stringify(order));
        if (statusBadge) {
          statusBadge.textContent = "Custom Layout Saved";
          statusBadge.className = "badge badge-secondary";
        }
        if (showNotification && typeof window.showToast === "function") {
          window.showToast("Dashboard layout saved.", "success");
        }
      } catch (e) {
        if (showNotification && typeof window.showToast === "function") {
          window.showToast("Unable to save layout in browser storage.", "error");
        }
      }
    }

    // 2. Restore saved layout on initial load (before charts finalize sizing)
    try {
      const rawSaved = localStorage.getItem(cfg.storageKey);
      if (rawSaved) {
        const parsed = JSON.parse(rawSaved);
        if (Array.isArray(parsed) && parsed.length > 0) {
          applyOrder(parsed);
          if (statusBadge) {
            statusBadge.textContent = "Custom Layout Active";
            statusBadge.className = "badge badge-secondary";
          }
        }
      }
    } catch (_) {
      // Fall back silently to default order
    }

    // 3. Initialize SortableJS instance
    let isCustomizing = false;
    const sortable = Sortable.create(grid, {
      animation: 200,
      easing: "cubic-bezier(0.25, 1, 0.5, 1)",
      handle: ".widget-drag-handle",
      draggable: ".dashboard-widget",
      filter: "a, button, select, input, textarea, label, canvas, .table-responsive, .zoomable-wrap, .filter-pills, .tabs-bar",
      preventOnFilter: false,
      ghostClass: "widget-ghost",
      chosenClass: "widget-chosen",
      dragClass: "widget-drag",
      swapThreshold: 0.65,
      delayOnTouchOnly: true,
      delay: 90,
      onStart: function () {
        if (typeof window.hideFloatingTooltip === "function") {
          window.hideFloatingTooltip();
        }
      },
      onEnd: function () {
        persistCurrentLayout(false);
        window.dispatchEvent(new CustomEvent("dashboardlayoutchanged", { detail: { gridId: cfg.gridId } }));
      },
    });

    function setCustomizeMode(active) {
      isCustomizing = active;
      grid.classList.toggle("customize-mode", active);
      sortable.option("handle", active ? null : ".widget-drag-handle");

      if (customizeBtn) {
        const label = customizeBtn.querySelector(".customize-btn-label");
        if (label) label.textContent = active ? "Done Customizing" : "Customize Dashboard";
        customizeBtn.classList.toggle("btn-teal", active);
        customizeBtn.classList.toggle("btn-secondary", !active);
        customizeBtn.setAttribute("aria-pressed", active ? "true" : "false");
      }
      if (saveBtn) {
        saveBtn.style.display = active ? "inline-flex" : saveBtn.dataset.alwaysVisible === "true" ? "inline-flex" : "none";
      }
    }

    if (customizeBtn) {
      customizeBtn.addEventListener("click", () => {
        setCustomizeMode(!isCustomizing);
        if (isCustomizing && typeof window.showToast === "function") {
          window.showToast("Customize mode enabled. Drag widgets to rearrange.", "info");
        }
      });
    }

    if (saveBtn) {
      saveBtn.addEventListener("click", () => {
        persistCurrentLayout(true);
        setCustomizeMode(false);
      });
    }

    if (resetBtn) {
      resetBtn.addEventListener("click", () => {
        try {
          localStorage.removeItem(cfg.storageKey);
        } catch (_) {}
        applyOrder(defaultOrder);
        setCustomizeMode(false);
        if (statusBadge) {
          statusBadge.textContent = "Default Layout";
          statusBadge.className = "badge badge-neutral";
        }
        if (typeof window.showToast === "function") {
          window.showToast("Default dashboard layout restored.", "info");
        }
      });
    }

    return {
      getCurrentOrder,
      applyOrder,
      reset: () => resetBtn && resetBtn.click(),
      save: () => saveBtn && saveBtn.click(),
    };
  };
})();
