/* Hapi platform branding for every basin-dashboard tab.
 *
 * One script, loaded on all tabs, makes each page a Hapi sub-page:
 *   - injects the "𓈗 Hapi" home link into the header (returns to the portal),
 *   - keeps Hapi as the PRIMARY footer brand and adds the active subsystem
 *     (Nile -> "INWO · Integrated Nile Water Observatory", else the basin's own
 *     name) as a line under the NRIAG|ADMiR lockup; links the lockup home,
 *   - hides Nile-only tabs (Northern Lakes) on other basins,
 *   - titles the page with the basin + Hapi.
 * The Hapi portal is derived as :8000 of the current host (override ?hapi=).
 */
(function () {
  "use strict";
  var HAPI_URL = new URLSearchParams(location.search).get("hapi")
    || (location.protocol + "//" + location.hostname + ":8000/");

  if (!document.getElementById("hapiBrandCss")) {
    var st = document.createElement("style");
    st.id = "hapiBrandCss";
    st.textContent =
      "a.hapi-home{display:inline-flex;align-items:center;gap:6px;font-size:13px;letter-spacing:1px;" +
      "padding:5px 12px;border:1px solid #164a55;border-radius:5px;color:#fff;text-decoration:none;" +
      "background:#08202b;font-weight:700;margin-right:8px}" +
      "a.hapi-home:hover{background:#0b2c3a;border-color:#22d3ee}" +
      "a.hapi-home .g{font-size:15px;color:#22d3ee}";      /* waves blue, Hapi white */
    document.head.appendChild(st);
  }

  var home = document.getElementById("hapiHome");
  if (!home) {
    var header = document.querySelector("header");
    if (header) {
      home = document.createElement("a");
      home.id = "hapiHome";
      home.className = "hapi-home";
      home.title = "Hapi — African Water Observatory (main page)";
      home.innerHTML = '<span class="g">𓈗</span> Hapi';
      header.insertBefore(home, header.firstChild);
    }
  }
  if (home) home.href = HAPI_URL;

  fetch("/api/v1/system/basin-context").then(function (r) { return r.json(); }).then(function (c) {
    var base = (document.title || "").split("—")[0].split("·")[0].trim() || "Dashboard";
    document.title = base + " — " + c.basin_label + " · Hapi";

    // Handles both brand variants: the fixed footer lockup (.inwo-brand) and
    // the sidebar lockup on the GIS page (.brand / .brand-abbr / .brand-full).
    var brand = document.querySelector(".inwo-brand") || document.querySelector(".brand");
    if (brand) {
      var abbr = brand.querySelector(".inwo-brand__abbr, .brand-abbr");
      var full = brand.querySelector(".inwo-brand__full, .brand-full");
      if (abbr && full) {
        // Hapi is ALWAYS the primary brand (three-wave glyph blue, "Hapi" white).
        abbr.innerHTML = '<span class="glyph">𓈗</span> <span class="brandname">Hapi</span>';
        full.textContent = "African Water Observatory";
        // The active subsystem is shown as its own line UNDER the NRIAG|ADMiR
        // lockup: the Nile deployment is INWO; every other basin names itself.
        var subName = c.is_nile
          ? "INWO · Integrated Nile Water Observatory"
          : (/basin$/i.test(c.basin_label) ? c.basin_label : c.basin_label + " Basin");
        var sub = brand.querySelector(".inwo-brand__subsystem");
        if (!sub) {
          sub = document.createElement("div");
          sub.className = "inwo-brand__subsystem";
          var label = brand.querySelector(".inwo-brand__label");
          if (label && label.parentNode) label.parentNode.insertBefore(sub, label.nextSibling);
          else brand.appendChild(sub);
        }
        sub.textContent = subName;
        brand.style.cursor = "pointer";
        brand.style.textDecoration = "none";
        if (brand.tagName === "A") brand.href = HAPI_URL;
        else brand.addEventListener("click", function () { location.href = HAPI_URL; });
      }
    }

    if (!c.is_nile) {
      // Northern Lakes (Manzala, Burullus, ...) are Egyptian Mediterranean
      // coastal lakes -- a NILE-ONLY feature. On any other basin, hide its nav
      // link AND gate the page itself (it is otherwise directly reachable and
      // would show Nile content on, e.g., the Rufiji deployment).
      if (/northern_lakes\.html/.test(location.pathname)) {
        location.replace("/");
        return;
      }
      document.querySelectorAll("nav a").forEach(function (a) {
        if (/northern_lakes\.html/.test(a.getAttribute("href") || "")) a.remove();
      });
    }
  }).catch(function () {});
})();
