(function () {
  "use strict";

  const page = document.body.dataset.productPage;
  if (!page) return;

  const panel = document.createElement("aside");
  panel.className = "inwo-product-dates";
  panel.setAttribute("aria-live", "polite");
  panel.innerHTML =
    '<div class="inwo-product-dates__title">Data used for this page</div>' +
    '<div class="inwo-product-dates__updated" hidden></div>' +
    '<div class="inwo-product-dates__rows">' +
    '<div class="inwo-product-dates__state">Loading observation dates…</div></div>' +
    '<div class="inwo-product-dates__note">Observation date · not update time</div>';
  document.body.appendChild(panel);

  const title = panel.querySelector(".inwo-product-dates__title");
  const updated = panel.querySelector(".inwo-product-dates__updated");
  const rows = panel.querySelector(".inwo-product-dates__rows");
  const note = panel.querySelector(".inwo-product-dates__note");
  let latestPayload = null;

  function isArabic() {
    return document.documentElement.lang === "ar" || document.documentElement.dir === "rtl";
  }

  function escapeHtml(value) {
    return String(value ?? "").replace(
      /[&<>"']/g,
      (character) =>
        ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
          character
        ],
    );
  }

  function render(payload) {
    latestPayload = payload;
    const arabic = isArabic();
    title.textContent = arabic ? "البيانات المستخدمة في هذه الصفحة" : "Data used for this page";
    note.textContent = arabic
      ? "تاريخ الرصد · وليس وقت تحديث النظام"
      : "Observation date · not update time";
    // "Last refreshed" — the site's own update time, distinct from the per-source
    // observation dates below. Shows visitors the data is actively maintained
    // (refreshed daily) even when a provider's latest observation lags.
    if (payload.last_updated) {
      const when = escapeHtml(String(payload.last_updated).slice(0, 10));
      const daily = payload.refresh_cadence === "daily";
      updated.innerHTML =
        '<span class="inwo-product-dates__live" style="color:#34d399" aria-hidden="true">●</span> ' +
        (arabic
          ? `آخر تحديث ${when}` + (daily ? " · يُحدَّث يوميًا" : "")
          : `Updated ${when}` + (daily ? " · refreshed daily" : ""));
      updated.hidden = false;
    } else {
      updated.hidden = true;
    }
    rows.innerHTML = payload.products
      .map(
        (product) =>
          '<div class="inwo-product-dates__row">' +
          `<span><b>${escapeHtml(product.label)}</b><small>${escapeHtml(product.source)}</small></span>` +
          `<time datetime="${escapeHtml(product.observation_date || "")}">` +
          `${escapeHtml(product.observation_date || (arabic ? "غير متاح" : "Unavailable"))}</time>` +
          "</div>",
      )
      .join("");
  }

  fetch(`/api/v1/system/product-dates?page=${encodeURIComponent(page)}`, {
    cache: "no-store",
  })
    .then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.json();
    })
    .then(render)
    .catch(() => {
      rows.innerHTML =
        '<div class="inwo-product-dates__state inwo-product-dates__state--error">' +
        (isArabic() ? "تواريخ الرصد غير متاحة" : "Observation dates unavailable") +
        "</div>";
    });

  new MutationObserver(() => {
    if (latestPayload) render(latestPayload);
  }).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["lang", "dir"],
  });
})();
