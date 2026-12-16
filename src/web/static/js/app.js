// Responsive navigation measurement & native dialog helpers

document.addEventListener("DOMContentLoaded", () => {
  // 1. Responsive Navbar (Modern Web Guidance)
  const header = document.querySelector(".site-header");
  const inner = header?.querySelector(".header-inner");
  const menu = header?.querySelector(".site-menu");

  if (header && inner && menu) {
    const syncNav = () => {
      header.classList.add("is-measuring");
      const wasOpen = menu.matches(":popover-open");
      if (wasOpen) menu.hidePopover();

      header.classList.add("is-wide");
      menu.removeAttribute("popover");
      const fits = inner.scrollWidth <= inner.clientWidth;

      if (!fits) {
        header.classList.remove("is-wide");
        menu.setAttribute("popover", "auto");
        if (wasOpen) menu.showPopover();
      }
      requestAnimationFrame(() => header.classList.remove("is-measuring"));
    };

    const ro = new ResizeObserver(syncNav);
    ro.observe(header);
    ro.observe(menu);
    syncNav();
  }

  // 2. Light-dismiss fallback for <dialog closedby="any"> on older browsers
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e, dialog) => {
      const r = dialog.getBoundingClientRect();
      return (
        e.clientX < r.left ||
        e.clientX > r.right ||
        e.clientY < r.top ||
        e.clientY > r.bottom
      );
    };
    for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
      let pressedOutside = false;
      dialog.addEventListener("pointerdown", (e) => {
        pressedOutside = outside(e, dialog);
      });
      dialog.addEventListener("pointerup", (e) => {
        if (pressedOutside && outside(e, dialog)) dialog.close();
      });
    }
  }
});

// Evidence Lightbox Dialog
window.openEvidenceModal = function (imageUrl, caption) {
  const dlg = document.getElementById("evidence-dialog");
  if (!dlg) return;
  const img = dlg.querySelector("#evidence-modal-img");
  const title = dlg.querySelector("#evidence-modal-title");
  img.src = imageUrl;
  img.alt = caption || "Violation evidence frame";
  title.textContent = caption || "Violation Evidence";
  if (!dlg.dataset.boundClose) {
    dlg.addEventListener("close", () => {
      dlg.returnValue = "";
    });
    dlg.dataset.boundClose = "1";
  }
  dlg.showModal();
};

// Update violation review status
window.updateViolationStatus = async function (id, status) {
  const res = await fetch(`/api/violations/${id}/status`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status }),
  });
  if (res.ok) {
    window.location.reload();
  }
};

// Delete violation record
window.deleteViolation = async function (id) {
  if (!confirm(`Delete violation #${id}?`)) return;
  const res = await fetch(`/api/violations/${id}`, { method: "DELETE" });
  if (res.ok) {
    window.location.reload();
  }
};
